"""E10 platform interfaces with read-only historical inputs for P1 and P2."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from pde_control.e3.l4.platform import NonlinearPlatform
from pde_control.e5.l1.portable_context import load_canonical_arrays
from pde_control.records import ROOT, file_hash, read_json

from .periodic import PeriodicPlatform, SPECS, apply_old_correction

CANONICAL_MANIFEST = Path("runs/e5/W0c/canonical_design_v1/manifest.json")
CANONICAL_ARRAYS = CANONICAL_MANIFEST.with_name("arrays.npz")

CANONICAL_SHA256 = "6a5faf226521caed8e3072a85311ae417cd9a577ba91ad65138af63f3d783592"
P2_LOCK = Path("runs/e4/W3/beta_lock.json")
P2_HANDOFF = Path("runs/e4/W3/online_handoff.json")
P2_SOLVER = Path("runs/e4/W3/calibration/r01/solver.json")
P2_REFERENCES = Path("runs/e4/W3/calibration/r01/truth/references.json")
P2_ARRAYS = P2_REFERENCES.with_name("truth_arrays.npz")

CANONICAL_INPUTS = (CANONICAL_MANIFEST, CANONICAL_ARRAYS)
HISTORICAL_INPUTS = {
    "P1": CANONICAL_INPUTS,
    "P2": (*CANONICAL_INPUTS, P2_LOCK, P2_HANDOFF, P2_SOLVER, P2_REFERENCES, P2_ARRAYS),
}

P3_DESIGN_SEED = 110303001
P3_EVALUATION_SEED = 110303002
P4_DESIGN_SEED = 110404001
P4_EVALUATION_SEED = 110404002
DESIGN_SEEDS = {"P3": P3_DESIGN_SEED, "P4": P4_DESIGN_SEED}
EVALUATION_SEEDS = {"P3": P3_EVALUATION_SEED, "P4": P4_EVALUATION_SEED}

EVALUATION_COUNT = 256
MPC_COUNT = 64
MPC_READING_COUNT = 16
DEFAULT_POLICY_STEPS = 50
DEFAULT_DIVERGENCE_STEPS = 400

@lru_cache(maxsize=2)
def _canonical(root):
    return load_canonical_arrays(root / CANONICAL_MANIFEST, manifest_sha256=CANONICAL_SHA256)

class HistoricalPlatform:
    """Historical physical coordinates and gains reconstructed from archive bytes."""

    def __init__(self, platform_id, root):
        self.platform_id = platform_id
        self.old_attempt = 1
        self.canonical = _canonical(root)
        base = self.canonical.base_platform()
        self.base = base
        self.phi, self.gamma, self.Q, self.R = base.phi, base.gamma, base.Q, base.R
        self.sigma0, self.S, self.x = base.sigma0, base.S, base.x
        self.k_old, self.k_star, self.k_lr = base.k_old, base.k_star, base.k_lr
        self.dt = .01
        self.plant = base
        self.archive_initial = self.canonical.arrays["evaluation_initial"]
        self.specification = {"dt": self.dt, "modes": len(self.phi),
                              "information_source": "truth", "method": "exact_discrete_map"}
        if platform_id == "P2":
            self._load_p2(root, base)

    def _load_p2(self, root, base):
        lock, handoff = read_json(root / P2_LOCK), read_json(root / P2_HANDOFF)
        solver, reference = read_json(root / P2_SOLVER), read_json(root / P2_REFERENCES)
        fixed = solver["passing_solver_candidate"]
        if (lock["status"], lock["beta"], lock["initial_amplitude_scale"]) != ("locked", 30., 1.):
            raise ValueError("P2 differs from the accepted E4 lock")
        if (lock["solver_receipt"] != str(P2_SOLVER) or lock["solver_sha256"] != file_hash(root / P2_SOLVER)
                or handoff["normalization_receipt"] != {"path": str(P2_REFERENCES),
                                                        "sha256": file_hash(root / P2_REFERENCES)}
                or reference["per_initial_array_path"] != str(P2_ARRAYS)
                or reference["per_initial_array_sha256"] != file_hash(root / P2_ARRAYS)):
            raise ValueError("P2 solver or public evaluation arrays differ from their receipts")
        if (fixed["beta"], fixed["method"], fixed["substeps"], fixed["points"], fixed["scale"]) != (
                30., "etdrk4", 16, 129, 1.):
            raise ValueError("P2 numerical constants differ from the historical platform")
        self.plant = NonlinearPlatform(30., substeps=16, points=129, method="etdrk4", base=base)
        self.specification = self.plant.specification
        with np.load(root / P2_ARRAYS, allow_pickle=False) as archive:
            if (not np.array_equal(archive["initial"], self.archive_initial)
                    or not np.array_equal(archive["gain_old"], self.k_old)):
                raise ValueError("P2 common evaluation initials or old policy differ from E4 archive")

    def true_step(self, q, a):
        return self.plant.true_step(np.asarray(q), np.asarray(a))

    def differentiable(self, *, device="cpu", dtype=None):
        import torch

        if self.platform_id == "P2":
            return self.plant.differentiable(device=device, dtype=dtype)
        dtype = torch.float64 if dtype is None else dtype
        diagonal = torch.tensor(self.phi.diagonal().copy(), dtype=dtype, device=device)
        gamma = torch.tensor(self.gamma.copy(), dtype=dtype, device=device)

        def forward(q, a):
            return q * diagonal + a @ gamma.T

        return forward

    def initial_states(self, rng, count):
        return rng.standard_normal((count, len(self.phi))) * np.sqrt(self.sigma0.diagonal())

def make_platform(platform_id, *, root=ROOT, old_correction=None):
    if platform_id in HISTORICAL_INPUTS:
        if old_correction is not None:
            raise ValueError("Historical P1/P2 constants and old controllers remain fixed")
        return HistoricalPlatform(platform_id, Path(root).resolve())
    if platform_id in SPECS:
        platform = PeriodicPlatform(SPECS[platform_id])
        if old_correction is not None:
            return apply_old_correction(platform, old_correction)
        return platform
    raise ValueError(f"Unknown E10 platform: {platform_id}")

def design_initial(plant):
    if hasattr(plant, "frozen_design_initial"):
        return plant.frozen_design_initial.copy()
    if plant.platform_id in HISTORICAL_INPUTS:
        key = "base_design_initial" if plant.platform_id == "P1" else "strong_design_initial"
        return plant.canonical.arrays[key].copy()
    rng = np.random.default_rng(DESIGN_SEEDS[plant.platform_id])
    return plant.initial_states(rng, EVALUATION_COUNT)

def evaluation_initial(plant):
    if hasattr(plant, "frozen_evaluation_initial"):
        return plant.frozen_evaluation_initial.copy()
    if plant.platform_id in HISTORICAL_INPUTS:
        return plant.archive_initial.copy()
    rng = np.random.default_rng(EVALUATION_SEEDS[plant.platform_id])
    return plant.initial_states(rng, EVALUATION_COUNT)
