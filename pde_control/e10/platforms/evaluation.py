"""Paired truth evaluation with a common initial bank and old-policy continuation."""

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from pde_control.e3.l1.evaluation import _old_tail
from pde_control.e3.l4.refined_evaluation import RoundoffAwareStep
from pde_control.platform import cost_matrix

from . import (DEFAULT_DIVERGENCE_STEPS, DEFAULT_POLICY_STEPS, EVALUATION_COUNT, MPC_COUNT,
               design_initial, evaluation_initial)

@dataclass(frozen=True)
class Evaluation:
    per_initial_cost: np.ndarray
    diverged_rows: np.ndarray
    physical_crossing_rows: np.ndarray
    integration_failure_rows: np.ndarray
    first_stage_cost: np.ndarray
    end_stage_cost: np.ndarray
    refinement: dict
    design_failure_rows: np.ndarray | None = None

    @property
    def design_failed(self):
        return self.design_failure_rows is not None and bool(self.design_failure_rows.any())

    @property
    def diverged(self):
        return bool(self.diverged_rows.any())

    @property
    def cost(self):
        return None if not np.isfinite(self.per_initial_cost).all() else float(self.per_initial_cost.mean())

    def row_slice(self, rows):
        return Evaluation(
            self.per_initial_cost[rows], self.diverged_rows[rows], self.physical_crossing_rows[rows],
            self.integration_failure_rows[rows], self.first_stage_cost[rows], self.end_stage_cost[rows],
            {**self.refinement, "scope": "shared-batch aggregate"},
            None if self.design_failure_rows is None else self.design_failure_rows[rows],
        )

def _quadratic(value, weight):
    return np.sum((value @ weight) * value, axis=-1)

def _refined_periodic(plant):
    bank = design_initial(plant)
    state_limit = 1.5 * np.linalg.norm(bank, axis=-1).max()
    action_limit = 6. * np.linalg.norm(bank @ plant.default_old_gain.T, axis=-1).max()
    stats = {"refined_rows": 0, "unresolved_rows": 0, "max_substeps": plant.spec.substeps}

    def step(state, action):
        nominal = plant.true_step(state, action)
        probe = (~np.isfinite(nominal).all(axis=-1)
                 | (np.linalg.norm(state, axis=-1) > state_limit)
                 | (np.linalg.norm(action, axis=-1) > action_limit))
        rows = np.flatnonzero(probe)
        stats["refined_rows"] += len(rows)
        previous = nominal[rows]
        for factor in (2, 4, 8, 16, 32):
            if not len(rows):
                break
            substeps = plant.spec.substeps * factor
            stats["max_substeps"] = max(stats["max_substeps"], substeps)
            estimates = plant.true_step(state[rows], action[rows], refined_substeps=substeps)
            error = np.linalg.norm(estimates - previous, axis=-1)
            scale = np.maximum(np.linalg.norm(state[rows], axis=-1), np.linalg.norm(estimates, axis=-1))
            accepted = np.isfinite(error) & (error <= 5e-6 * np.maximum(scale, 1.))
            nominal[rows[accepted]] = estimates[accepted]
            rows, previous = rows[~accepted], estimates[~accepted]
        nominal[rows] = np.nan
        stats["unresolved_rows"] += len(rows)
        return nominal

    return step, lambda: dict(stats)

def _checked_step(plant):
    if plant.platform_id == "P1":
        return plant.true_step, lambda: {}
    if plant.platform_id == "P2":
        step = RoundoffAwareStep(plant.plant, 1.)
        return step, step.diagnostics
    return _refined_periodic(plant)

def evaluate(plant, policy, *, initial_count=EVALUATION_COUNT,
             horizon=DEFAULT_POLICY_STEPS, divergence_steps=DEFAULT_DIVERGENCE_STEPS,
             checkpoint=None, checkpoint_binding=None, checkpoint_interval=480., model_count=1):
    """Price the evaluated policy's prefix and a paired old-policy tail.

    Follow the E9 P1 convention for longer deployment diagnostics. If
    divergence_steps exceeds horizon, those extra steps price no costs.
    Stateful policies see the original batch arrangement at every step,
    preserving their per-initial online warm starts.
    """
    if initial_count not in (MPC_COUNT, EVALUATION_COUNT):
        raise ValueError("Evaluation requires the common 256 bank or its fixed 64-row MPC prefix")
    if type(horizon) is not int or type(divergence_steps) is not int or not 0 < horizon <= divergence_steps:
        raise ValueError("Require positive ordered evaluation horizons")
    if type(model_count) is not int or model_count < 1:
        raise ValueError("Require a positive count of independently evaluated policies")
    state = np.tile(evaluation_initial(plant)[:initial_count], (model_count, 1))
    total_rows = len(state)
    step, diagnostics = _checked_step(plant)
    norm_limit = 10. * np.linalg.norm(state, axis=-1)
    reset = getattr(policy, "reset", None)
    if reset is not None:
        reset()
    costs = np.zeros(total_rows)
    integration_failure = np.zeros(total_rows, dtype=bool)
    bad = integration_failure.copy()
    crossing = integration_failure.copy()
    design_failure = integration_failure.copy()
    trailing = np.zeros((min(20, divergence_steps), total_rows))
    first_stage = np.full(total_rows, np.nan)
    switch = np.full_like(state, np.nan)
    start_index = 0
    previous_diagnostics = {}
    checkpoint = None if checkpoint is None else Path(checkpoint)
    if checkpoint is not None:
        import torch
        from pde_control.models import _atomic_save

        if not checkpoint_binding:
            raise ValueError("A resumable truth evaluation requires a policy and protocol binding")
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["binding"] != checkpoint_binding:
                raise ValueError("Evaluation checkpoint differs from the requested policy or protocol")
            start_index = saved["next_step"]
            previous_diagnostics = saved.get("refinement", {})
            arrays = [saved[key].numpy() for key in ("state", "costs", "integration_failure",
                                                      "bad", "crossing", "trailing",
                                                      "first_stage", "switch")]
            state, costs, integration_failure, bad, crossing, trailing, first_stage, switch = arrays
            if "design_failure" in saved:
                design_failure = saved["design_failure"].numpy()
            if saved["policy_state"] is not None:
                policy.batch.load_state_dict(saved["policy_state"])
    last_checkpoint = time.monotonic()

    def combined_diagnostics():
        current = diagnostics()
        for name, amount in previous_diagnostics.items():
            if "rows" in name:
                current[name] += amount
            if name == "max_substeps":
                current[name] = max(current[name], amount)
        return current

    def save(index):
        arrays = {"state": state, "costs": costs, "integration_failure": integration_failure,
                  "bad": bad, "crossing": crossing, "trailing": trailing,
                  "first_stage": first_stage, "switch": switch, "design_failure": design_failure}
        _atomic_save(checkpoint, {
            **{key: torch.from_numpy(value) for key, value in arrays.items()},
            "binding": checkpoint_binding, "next_step": index + 1,
            "refinement": combined_diagnostics(),
            "policy_state": policy.batch.state_dict() if hasattr(policy, "batch") else None,
        })

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            for index in range(start_index, divergence_steps):
                action = np.asarray(policy(state), dtype=np.float64)
                if action.shape != (total_rows, len(plant.R)):
                    raise ValueError("Policy action batch does not match the evaluation bank")
                invalid = ~np.isfinite(action).all(axis=-1)
                progress = getattr(getattr(policy, "batch", None), "last", None)
                if progress is not None:
                    solver_ok = progress["optimizer_finite"] & progress["unprotected_finite"]
                    if policy.batch.protected:
                        solver_ok &= progress["protected_finite"]
                    solver_ok = solver_ok.detach().cpu().numpy().reshape(total_rows)
                    design_failure |= ~bad & (~solver_ok | invalid)
                action = np.where((bad | invalid)[:, None], 0., action)
                advanced = step(state, action)
                finite = np.isfinite(advanced).all(axis=-1)
                integration_failure |= ~finite & ~invalid & ~bad
                crossing |= finite & ~bad & ~invalid & (np.linalg.norm(advanced, axis=-1) > norm_limit)
                stage = _quadratic(state, plant.Q) + _quadratic(action, plant.R)
                bad |= invalid | ~finite | ~np.isfinite(stage)
                stage = np.where(bad, np.inf, stage)
                if index == 0:
                    first_stage = stage
                if index < horizon:
                    costs += stage
                if index == horizon - 1:
                    switch = np.where(bad[:, None], np.nan, advanced)
                if index >= divergence_steps - len(trailing):
                    trailing[index - (divergence_steps - len(trailing))] = stage
                state = np.where(bad[:, None], 0., advanced)
                if checkpoint is not None and (index + 1 == divergence_steps
                                               or time.monotonic() - last_checkpoint >= checkpoint_interval):
                    save(index)
                    last_checkpoint = time.monotonic()
            if plant.platform_id == "P1":
                terminal = cost_matrix(plant.phi, plant.gamma, plant.Q, plant.R, plant.k_old)
                tail = _quadratic(switch, terminal)
            else:
                tail, tail_steps, tail_converged = _old_tail(switch, true_step=step, Q=plant.Q,
                                                              R=plant.R, old_gain=plant.k_old)
            tail_invalid = ~np.isfinite(tail)
            integration_failure |= tail_invalid & ~bad
            costs += np.where(tail_invalid, np.inf, tail)
    finally:
        if reset is not None:
            reset()

    refinement = combined_diagnostics()
    if plant.platform_id != "P1":
        refinement.update(old_tail_steps=tail_steps, old_tail_converged=tail_converged)
    return Evaluation(costs, bad | crossing | tail_invalid, crossing, integration_failure,
                      first_stage, trailing.mean(axis=0), refinement, design_failure)
