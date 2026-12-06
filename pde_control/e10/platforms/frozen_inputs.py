"""Load admitted controls and verify fixed initial-bank identity on each worker."""

from dataclasses import asdict

import numpy as np

from pde_control.control import array_digest

from pde_control.release.runtime import historical_platform as make_platform

from . import EVALUATION_COUNT, MPC_COUNT, design_initial, evaluation_initial
from .periodic import PeriodicPlatform, SPECS

BANK_FIELDS = ("design_initial_sha256", "evaluation_initial_sha256", "mpc_evaluation_initial_sha256")

def _gain(record, platform):
    gain = np.asarray(record["gain_old_truth"], dtype=np.float64)
    shape = (SPECS[platform].actuator_count, SPECS[platform].points) if platform in SPECS else (3, 64)
    if (record.get("schema") != "e10-stage0-old-stability-v1" or record["platform"] != platform
            or gain.shape != shape or not np.isfinite(gain).all()
            or array_digest(gain) != record["gain_old_sha256"]):
        raise ValueError("The sealed old-feedback matrix does not match its platform or digest")
    return gain

def bank_digests(design, evaluate):
    return dict(zip(BANK_FIELDS, map(array_digest, (design, evaluate, evaluate[:MPC_COUNT]))))

def admitted_platform(platform, admission, *, original_admission=None, banks=None, verify_banks=True):
    """Use archived feedback bytes; never reoptimize an admitted periodic baseline."""
    old = _gain(admission, platform)
    if not admission["old_stability_passed"]:
        raise ValueError("Runtime requires the admitted old policy")
    if platform in SPECS:
        spec = SPECS[platform]
        if any(admission["specification"][key] != val for key, val in asdict(spec).items()):
            raise ValueError("Admitted periodic PDE constants differ from the implementation")
        if original_admission is None or original_admission["old_attempt"] != 1:
            raise ValueError("The archived first-attempt gain is needed for the fixed action scale")
        initial = _gain(original_admission, platform)
        plant = PeriodicPlatform(spec, admitted_feedback=(initial, old, admission))
    else:
        plant = make_platform(platform)
        if not np.array_equal(plant.k_old, old):
            raise ValueError("Historical P1/P2 old feedback differs from its admission")
    if banks is not None:
        with np.load(banks, allow_pickle=False) as data:
            design, evaluate = data["design_initial"], data["evaluation_initial"]
        if any(bank.shape != (EVALUATION_COUNT, len(plant.Q)) or bank.dtype != np.float64
               or not np.isfinite(bank).all() for bank in (design, evaluate)):
            raise ValueError("Archived initial bank shape or dtype differs")
        plant.frozen_design_initial, plant.frozen_evaluation_initial = design, evaluate
    if verify_banks or banks is not None:
        observed = bank_digests(design_initial(plant), evaluation_initial(plant))
        if any(observed[key] != admission[key] for key in BANK_FIELDS):
            raise ValueError("The fixed design or evaluation initial bank differs from the admission digest")
    return plant
