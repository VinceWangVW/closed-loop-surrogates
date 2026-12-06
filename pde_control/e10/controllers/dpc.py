"""Protected finite-horizon linear-gain DPC and ensemble-pessimistic DPC."""

from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch

from pde_control import control
from pde_control.e6.l4.protected_dpc import _save_checkpoint
from .common import action_scale, model_batch, quad, tensor

@dataclass(frozen=True)
class DPCSpec:
    horizon: int = 50
    iterations: int = 1000
    eta: float = .01
    dtype: str = "float64"
    seed_gain_jitter: float = 1e-4

    def __post_init__(self):
        if self.horizon < 1 or self.iterations < 1 or self.eta <= 0 or self.seed_gain_jitter < 0:
            raise ValueError("Invalid DPC settings")
        if self.dtype not in ("float64", "float32"):
            raise ValueError("Invalid DPC dtype")

def _design_objective(forward, ensemble, gain, initial, Q, R, terminal, horizon, weight, rms):
    q = initial
    running = q.new_zeros(len(q))
    for _ in range(horizon):
        actions = q @ gain.mT
        running = running + (quad(q, Q) + quad(actions, R)).mean(dim=1)
        if ensemble:
            predictions = torch.stack([member(q, actions) for member in ensemble], dim=1)
            centered = predictions - predictions.mean(dim=1, keepdim=True)
            dispersion = torch.linalg.vector_norm(centered, dim=(1, 3)) / len(ensemble)**.5
            running = running + weight * dispersion.mean(dim=1) / rms
        q = forward(q, actions)
    return running if terminal is None else running + quad(q, terminal).mean(dim=1)

def design_dpc(models, plant, initial, terminal, *, spec=DPCSpec(), seeds=None, device="cpu",
               ensemble=None, weights=None, next_state_rms=None, checkpoint=None, binding=None,
               checkpoint_interval=480.0, vectorize=True, stop_after=None):
    """Optimize a group of controllers and preserve both selected gains.

    Model groups share one fixed design distribution and method input. Each seed
    has its own parameter slice and Adam moments. Use a null seed for the exact
    old-feedback initialization and real optimization seeds for true references.
    The penalty uses five deterministic members, including the design model.
    """
    models = tuple(models)
    count = len(models)
    seeds = [None] * count if seeds is None else list(seeds)
    if count == 0 or len(seeds) != count:
        raise ValueError("Each design needs one model and its own seed entry")
    if stop_after is not None and not 1 <= stop_after <= spec.iterations:
        raise ValueError("The timing prefix must be inside the DPC budget")
    dtype = getattr(torch, spec.dtype)
    device = torch.device(device)
    action_rms, state_rms = action_scale(plant)
    old, Q, R, q0 = (tensor(value, device=device, dtype=dtype)
                     for value in (plant.k_old, plant.Q, plant.R, initial))
    if q0.ndim != 2 or q0.shape[-1] != old.shape[-1]:
        raise ValueError("Initial states must match the plant")
    q0 = q0.expand(count, -1, -1)
    if terminal is not None:
        terminal = tensor(terminal, device=device, dtype=dtype)
        if terminal.shape != Q.shape or not terminal.isfinite().all().item():
            raise ValueError("Fixed terminal must be a finite matrix in physical state coordinates")
    policy_dim = min(8, Q.shape[0]) if plant.platform_id in ("P1", "P2") else Q.shape[0]
    if policy_dim < old.shape[1] and old[:, policy_dim:].count_nonzero().item():
        raise ValueError("Historical design assumes old gain support in the first eight modes")
    net = model_batch(models, device=device, dtype=dtype, vectorize=vectorize)
    group = ()
    weight = torch.zeros(count, device=device, dtype=dtype)
    rms = torch.ones_like(weight)
    if ensemble is not None:
        ensemble = tuple(tuple(group) for group in ensemble)
        if len(ensemble) != count or any(len(row) != 5 or row[0] is not model
                                         for row, model in zip(ensemble, models)):
            raise ValueError("Each design needs its ordered ensemble of five starting at the design model")
        group = (net, *(model_batch(row, device=device, dtype=dtype, vectorize=vectorize)
                        for row in zip(*[row[1:] for row in ensemble])))
        weight = tensor(weights, device=device, dtype=dtype).reshape(count)
        rms = tensor(next_state_rms, device=device, dtype=dtype).reshape(count)
        if not weight.isfinite().all().item() or torch.any(weight < 0).item() or not (
                rms.isfinite().all().item() and torch.all(rms > 0).item()):
            raise ValueError("Invalid pessimistic DPC penalty or normalization")
    elif weights is not None or next_state_rms is not None:
        raise ValueError("Ensemble penalty requires the five models")

    def effective(delta):
        lead = old[:, :policy_dim] + (action_rms / state_rms) * delta
        tail = old[:, policy_dim:].expand(count, -1, -1)
        return torch.cat((lead, tail), dim=-1)

    def objective(gain):
        return _design_objective(net, group, gain, q0, Q, R, terminal, spec.horizon, weight, rms)

    jitter = np.stack([np.zeros((len(R), policy_dim)) if seed is None
                       else np.random.default_rng(seed).standard_normal((len(R), policy_dim))
                       * spec.seed_gain_jitter for seed in seeds])
    parameter = tensor(jitter, device=device, dtype=dtype).requires_grad_()
    optimizer = torch.optim.Adam([parameter], lr=spec.eta, foreach=False)
    active = torch.ones(count, device=device, dtype=torch.bool)
    protected = old.expand(count, -1, -1).clone()
    with torch.no_grad():
        best = objective(protected)
    best = torch.where(best.isfinite(), best, torch.full_like(best, torch.inf))
    traces = [[] for _ in models]
    failures = [None] * count
    updates = [0] * count
    start_iteration = 0
    elapsed = 0.0
    checkpoint = Path(checkpoint) if checkpoint is not None else None
    if checkpoint is not None and binding is None:
        raise ValueError("Resumable DPC requires a caller binding for all model bytes")
    checkpoint_key = {
        "schema": "e10-dpc-v1", "caller": binding, "settings": asdict(spec), "seeds": seeds,
        "group_count": count, "device_type": device.type, "torch": str(torch.__version__),
        "initial": control.array_digest(np.asarray(initial)),
        "terminal": None if terminal is None else control.array_digest(terminal.cpu().numpy()),
        "plant": plant.platform_id, "old": control.array_digest(np.asarray(plant.k_old)),
        "weight": weight.tolist(), "rms": rms.tolist(),
    }
    if checkpoint is not None and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["key"] != checkpoint_key:
            raise ValueError("DPC checkpoint binding does not match the supplied inputs")
        with torch.no_grad():
            parameter.copy_(state["parameter"])
        optimizer.load_state_dict(state["optimizer"])
        active, protected, best = (state[name].to(device) for name in ("active", "protected", "best"))
        traces, failures, updates = (state[name] for name in ("traces", "failures", "updates"))
        start_iteration, elapsed = state["iteration"], state["elapsed"]

    started = time.monotonic()
    last_checkpoint = started

    def save(iteration):
        if checkpoint is not None:
            _save_checkpoint(checkpoint, {
                "key": checkpoint_key, "parameter": parameter.detach().cpu(),
                "optimizer": optimizer.state_dict(), "active": active.cpu(), "protected": protected.cpu(),
                "best": best.cpu(), "traces": traces, "failures": failures, "updates": updates,
                "iteration": iteration, "elapsed": elapsed + time.monotonic() - started,
            })

    def retain(value, gain, valid):
        nonlocal protected, best
        improved = valid & value.isfinite() & (value < best - 1e-10)
        protected = torch.where(improved[:, None, None], gain, protected)
        best = torch.where(improved, value, best)

    limit = spec.iterations if stop_after is None else stop_after
    for iteration in range(start_iteration, limit):
        if not active.any().item():
            break
        if iteration == spec.iterations // 2:
            optimizer.param_groups[0]["lr"] = .3 * spec.eta
        if iteration == 3 * spec.iterations // 4:
            optimizer.param_groups[0]["lr"] = .1 * spec.eta
        optimizer.zero_grad(set_to_none=True)
        current = effective(parameter)
        loss = objective(current)
        valid_loss = loss.isfinite()
        gradient, = torch.autograd.grad(
            torch.where(active & valid_loss, loss, torch.zeros_like(loss)).sum(), parameter)
        valid_gradient = gradient.isfinite().flatten(1).all(dim=1)
        with torch.no_grad():
            retain(loss, current, active)
            passed = valid_loss & valid_gradient
            for index, (was_active, value, loss_ok, update_ok) in enumerate(zip(
                    active.tolist(), loss.tolist(), valid_loss.tolist(), passed.tolist())):
                if was_active:
                    traces[index].append(value if loss_ok else None)
                    if update_ok:
                        updates[index] += 1
                    else:
                        failures[index] = "nonfinite_dpc_gradient" if loss_ok else "nonfinite_dpc_loss"
            active &= passed
            old_parameter = parameter.detach().clone()
            parameter.grad = torch.where(active[:, None, None], gradient, torch.zeros_like(gradient))
            optimizer.step()
            parameter.copy_(torch.where(active[:, None, None], parameter, old_parameter))
            for index, update_finite in enumerate(parameter.isfinite().flatten(1).all(dim=1).tolist()):
                if not update_finite:
                    failures[index] = "nonfinite_dpc_update"
                    active[index] = False
        if iteration + 1 == limit or time.monotonic() - last_checkpoint >= checkpoint_interval:
            save(iteration + 1)
            last_checkpoint = time.monotonic()
    with torch.no_grad():
        raw = effective(parameter)
        endpoint = objective(raw)
        retain(endpoint, raw, active)
    for index, finite_endpoint in enumerate(endpoint.isfinite().tolist()):
        if not finite_endpoint and failures[index] is None:
            failures[index] = "nonfinite_dpc_endpoint"
    return [
        {
            "gain": protected[index].cpu().numpy(),
            "unprotected_gain": (raw[index].cpu().numpy() if raw[index].isfinite().all().item() else None),
            "status": failures[index] or ("planned_prefix" if limit < spec.iterations else "complete"),
            "trace": traces[index],
            "endpoint_objective": float(endpoint[index]) if endpoint[index].isfinite().item() else None,
            "best_objective": float(best[index]) if best[index].isfinite().item() else None,
            "updates": updates[index],
            "wall_seconds_group": elapsed + time.monotonic() - started,
        }
        for index in range(count)
    ]
