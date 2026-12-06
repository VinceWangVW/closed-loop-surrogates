"""Warm-started gradient MPC, batched across models and initial states."""

from dataclasses import dataclass

import numpy as np
import torch

from .common import action_scale, model_batch, quad, tensor

@dataclass(frozen=True)
class MPCSpec:
    horizon: int = 15
    iterations: int = 64
    eta: float = .03
    dtype: str = "float64"
    seed_action_jitter: float = 1e-4

    def __post_init__(self):
        if self.horizon < 1 or self.iterations < 1 or self.eta <= 0 or self.seed_action_jitter < 0:
            raise ValueError("Invalid MPC settings")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("Invalid MPC dtype")

class MPCBatch:
    """An independent optimization trajectory per model and evaluation initial."""

    def __init__(self, models, plant, terminal, *, spec=MPCSpec(), seeds=None,
                 protected=True, device="cpu", vectorize=True):
        models = tuple(models)
        self.spec = spec
        self.protected = protected
        self.device, self.dtype = torch.device(device), getattr(torch, spec.dtype)
        self.models = len(models)
        self.forward = model_batch(models, device=self.device, dtype=self.dtype, vectorize=vectorize)
        seeds = [None] * self.models if seeds is None else list(seeds)
        if len(seeds) != self.models:
            raise ValueError("Each MPC forward map needs an optimization seed entry")
        self.seeds = tuple(seeds)
        self.Q, self.R, self.old = [tensor(a, device=self.device, dtype=self.dtype)
                                    for a in (plant.Q, plant.R, plant.k_old)]
        self.terminal = None if terminal is None else tensor(terminal, device=self.device, dtype=self.dtype)
        if self.terminal is not None and (self.terminal.shape != self.Q.shape
                                          or not self.terminal.isfinite().all().item()):
            raise ValueError("Fixed terminal must be a finite physical-state matrix")
        self.action_scale = action_scale(plant)[0]
        self.reset()

    def reset(self):
        self.previous_plan = None
        self.last = None

    def state_dict(self):
        return {"previous_plan": None if self.previous_plan is None else self.previous_plan.detach().cpu().clone()}

    def load_state_dict(self, state):
        plan = state["previous_plan"]
        if plan is not None and (plan.ndim != 4 or plan.shape[0] != self.models
                                 or plan.shape[-2:] != (self.spec.horizon, self.R.shape[0])):
            raise ValueError("Checkpoint MPC plan has the wrong shape")
        self.previous_plan = None if plan is None else plan.to(self.device, dtype=self.dtype)
        self.last = None

    def _baseline(self, initial):
        q = initial
        actions = []
        for _ in range(self.spec.horizon):
            u = q @ self.old.T
            actions.append(u / self.action_scale)
            q = self.forward(q, u)
        return torch.stack(actions, dim=-2)

    def _objective(self, initial, plan):
        q = initial
        value = initial.new_zeros(initial.shape[:-1])
        for t in range(self.spec.horizon):
            u = plan[..., t, :] * self.action_scale
            value = value + quad(q, self.Q) + quad(u, self.R)
            q = self.forward(q, u)
        return value if self.terminal is None else value + quad(q, self.terminal)

    def _perturbation(self, plan):
        shape = tuple(plan.shape[1:])
        perturbations = [np.zeros(shape) if seed is None else
                         np.random.default_rng(seed).standard_normal(shape) * self.spec.seed_action_jitter
                         for seed in self.seeds]
        return tensor(np.stack(perturbations), device=self.device, dtype=self.dtype)

    @torch.enable_grad()
    def step(self, q):
        q = tensor(q, device=self.device, dtype=self.dtype).detach()
        if q.ndim != 3 or q.shape[0] != self.models or q.shape[-1] != self.Q.shape[0]:
            raise ValueError("MPC expects [models, initials, states] with fixed row ordering")
        with torch.no_grad():
            baseline = self._baseline(q)
            best_value = self._objective(q, baseline)
            best_value = torch.where(best_value.isfinite(), best_value, torch.full_like(best_value, torch.inf))
            best_plan = baseline
            if self.previous_plan is None:
                start = baseline + self._perturbation(baseline)
            else:
                if self.previous_plan.shape != baseline.shape:
                    raise ValueError("Reset MPC before changing the active initial-state rows")
                shifted = torch.cat((self.previous_plan[..., 1:, :], baseline[..., -1:, :]), dim=-2)
                shifted_ok = shifted.isfinite().flatten(-2).all(dim=-1)
                start = torch.where(shifted_ok[..., None, None], shifted, baseline)

        def retain(cost, plan):
            nonlocal best_plan, best_value
            better = cost.isfinite() & (cost < best_value - 1e-10)
            best_plan = torch.where(better[..., None, None], plan, best_plan)
            best_value = torch.where(better, cost, best_value)

        plan = start.detach().clone().requires_grad_()
        optimizer = torch.optim.Adam([plan], lr=self.spec.eta, foreach=False)
        active = plan.detach().isfinite().flatten(-2).all(dim=-1)
        for _ in range(self.spec.iterations):
            optimizer.zero_grad(set_to_none=True)
            value = self._objective(q, plan)
            finite_value = active & value.isfinite()
            gradient, = torch.autograd.grad(torch.where(finite_value, value, 0.0).sum(), plan)
            with torch.no_grad():
                retain(value, plan)
                active &= finite_value & gradient.isfinite().flatten(-2).all(dim=-1)
                if not active.any().item():
                    break
                previous = plan.detach().clone()
                plan.grad = torch.where(active[..., None, None], gradient, 0.0)
                optimizer.step()
                plan.copy_(torch.where(active[..., None, None], plan, previous))
        with torch.no_grad():
            unprotected = self._objective(q, plan)
            retain(unprotected, plan)
            selected = best_plan if self.protected else plan
            proposed = selected[..., 0, :] * self.action_scale
            # Protection may fall back to the old law if the surrogate cannot
            # even price its baseline. The unprotected rollout retains NaNs.
            action = (torch.where(best_value.isfinite()[..., None], proposed, q @ self.old.T)
                      if self.protected else proposed)
            self.previous_plan = selected.detach()
            self.last = {
                "unprotected_finite": unprotected.isfinite(),
                "protected_finite": best_value.isfinite(),
                "optimizer_finite": active,
            }
        return action

class MPC:
    """Single-model MPC callable usable by NumPy or torch rollout code."""

    def __init__(self, model, plant, terminal, *, spec=MPCSpec(), seed=None,
                 device="cpu", protected=True):
        self.batch = MPCBatch([model], plant, terminal, spec=spec, seeds=[seed],
                              protected=protected, device=device)

    def reset(self):
        self.batch.reset()

    def __call__(self, q):
        is_tensor = isinstance(q, torch.Tensor)
        q_tensor = tensor(q, device=self.batch.device, dtype=self.batch.dtype)
        one = q_tensor.ndim == 1
        if one:
            q_tensor = q_tensor.unsqueeze(0)
        result = self.batch.step(q_tensor.unsqueeze(0))[0]
        if one:
            result = result[0]
        if is_tensor:
            return result.to(device=q.device, dtype=q.dtype)
        return result.to(device="cpu", dtype=torch.float64).numpy()
