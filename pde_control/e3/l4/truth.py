"""Truth-only W4 reference policies, checked rollout and curvature probes."""

import numpy as np

from pde_control.platform import A_RMS

from .calibration import calibration_sample
from .platform import NonlinearPlatform

class CheckedStep:
    """Refine out-of-envelope or nonfinite trial rows in true rollouts."""

    def __init__(self, plant, scale):
        self.plant = plant
        q, direction = calibration_sample(plant, 256)
        q = scale * q
        old = q @ plant.k_old.T
        delta = q @ (plant.k_lr - plant.k_old).T
        checked_actions = [old, old + delta, old - delta, old + 6*A_RMS*direction,
                           old - 6*A_RMS*direction]
        self.state_limit = float(np.max(np.linalg.norm(q, axis=-1)))
        self.action_limit = float(max(np.max(np.linalg.norm(a, axis=-1)) for a in checked_actions))
        self.refined_rows = self.recovered_rows = self.unresolved_rows = 0
        self.max_substeps = plant.substeps
        self._solvers = {}

    def __call__(self, q, a):
        nominal = self.plant.true_step(q, a)
        probe = (~np.isfinite(nominal).all(axis=-1)
                 | (np.linalg.norm(q, axis=-1) > self.state_limit)
                 | (np.linalg.norm(a, axis=-1) > self.action_limit))
        rows = np.flatnonzero(probe)
        self.refined_rows += len(rows)
        last = nominal[rows]
        for factor in (2, 4, 8, 16, 32, 64):
            if not len(rows):
                break
            substeps = factor * self.plant.substeps
            if substeps not in self._solvers:
                self._solvers[substeps] = NonlinearPlatform(
                    self.plant.beta, substeps=substeps, points=self.plant.points,
                    method=self.plant.method, base=self.plant.base,
                )
            self.max_substeps = max(self.max_substeps, substeps)
            with np.errstate(over="ignore", invalid="ignore"):
                estimate = self._solvers[substeps].true_step(q[rows], a[rows])
                diff = np.linalg.norm(last - estimate, axis=-1)
                magnitude = np.linalg.norm(estimate - q[rows], axis=-1)
                ok = np.isfinite(diff) & np.isfinite(magnitude) & (diff <= 5e-5 * np.maximum(magnitude, 1e-14))
            nominal[rows[ok]] = estimate[ok]
            self.recovered_rows += int(ok.sum())
            rows, last = rows[~ok], estimate[~ok]
        self.unresolved_rows += len(rows)
        nominal[rows] = np.nan
        return nominal

    def diagnostics(self):
        return {"refined_step_rows_truth": self.refined_rows,
                "converged_refined_step_rows_truth": self.recovered_rows,
                "unresolved_integration_step_rows_truth": self.unresolved_rows,
                "max_substeps": self.max_substeps,
                "probe_state_norm_limit": self.state_limit,
                "probe_action_norm_limit": self.action_limit}
