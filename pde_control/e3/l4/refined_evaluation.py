"""Re-evaluate saved gains when step refinement reaches the float64 floor."""

import numpy as np

from .platform import NonlinearPlatform
from .truth import CheckedStep

class RoundoffAwareStep(CheckedStep):
    """Preserve the relative increment test with a machine-precision floor."""

    def __init__(self, plant, scale):
        super().__init__(plant, scale)
        self.roundoff_floor_rows = 0

    def __call__(self, q, a):
        nominal = self.plant.true_step(q, a)
        qnorm = np.linalg.norm(q, axis=-1)
        probe = (~np.isfinite(nominal).all(axis=-1)
                 | (qnorm > self.state_limit) | (np.linalg.norm(a, axis=-1) > self.action_limit))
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
                relative = 5e-5 * np.maximum(magnitude, 1e-14)
                state_scale = np.maximum(qnorm[rows], np.linalg.norm(estimate, axis=-1))
                floor = 64*np.finfo(np.float64).eps * np.maximum(state_scale, 1.)
                ok = np.isfinite(diff) & np.isfinite(magnitude) & (diff <= np.maximum(relative, floor))
            self.roundoff_floor_rows += int(np.count_nonzero(ok & (diff > relative)))
            nominal[rows[ok]] = estimate[ok]
            self.recovered_rows += int(ok.sum())
            rows, last = rows[~ok], estimate[~ok]
        self.unresolved_rows += len(rows)
        nominal[rows] = np.nan
        return nominal
