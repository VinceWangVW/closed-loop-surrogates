"""Reuse E10's registered controller design and endpoint definitions for E10X."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from pde_control.e10 import protocol
from pde_control.e10.controllers import design_dpc, design_lr, linear_policy
from pde_control.e10.platforms import design_initial
from pde_control.e10.platforms.references import inputs
from pde_control.e10.production_science import Science
from pde_control.e10.readings import policy_readings

def controller_design(method, model, plant, gate, train_states, old_estimate, *, seed,
                      checkpoint, binding):
    """Use archived seeds and production recipes, changing only the design model."""
    if method == "LR":
        result, = design_lr([model], plant, [train_states], [old_estimate], device="cpu")
        return {**result, "device": "cpu"}

    terminal, spec = inputs(plant, "DPC", gate["terminal"])
    result, = design_dpc([model], plant, design_initial(plant), terminal, spec=spec,
                         seeds=[seed], device="cuda", checkpoint=checkpoint, binding=binding)
    return {**result, "optimization_seed": seed, "penalty_weight": None,
            "specification": asdict(spec), "device": "cuda"}

def predicted_cost_ratio(design, model, plant, gate, old_estimate):
    """Reapply E10's design-model OPE to the newly sealed gain."""
    if protocol.gain_design_failed(design):
        return {"value": None, "status": "undefined", "information": "free",
                "reason": design["status"]}
    _, spec = inputs(plant, "DPC", gate["terminal"])
    readings = policy_readings([model], linear_policy(design["gain"]), old_gain=old_estimate,
                               initials=design_initial(plant), Q=plant.Q, R=plant.R,
                               horizon=spec.horizon, next_state_rms=None)
    rho = readings["ope_design"]
    if rho["value"] is None or not np.isfinite(rho["value"]):
        return {**rho, "value": None, "status": "undefined",
                "reason": "corrected_rollout_nonfinite_or_old_cost_nonpositive"}
    return rho

def true_endpoint(method, design, plant, gate, metadata, directory, binding):
    """Use E10's 256-initial-condition endpoint and protection/failure rules."""
    # MPC's matched reference is irrelevant to both fixed-gain methods here.
    gate = {**gate, "matched_references": {"DPC": gate["matched_references"]["DPC"]}}
    science = Science(SimpleNamespace(rehearsal=False), directory, metadata["unit_id"],
                      {"experiment": "A", "arm": "natural"}, plant, gate, None, [], device="cpu")
    endpoint = science.endpoints(method, design, binding)
    if "j_unprotected" in endpoint:
        return {**endpoint, "unprotected_source": "evaluated_raw_design"}
    if endpoint["design_failed"]:
        source = "step1_old_fallback" if design["status"] == "e10x_abstained" else "m1_old_fallback"
    elif method == "LR":
        source = "same_lr_gain"
    else:
        return {**endpoint, "unprotected_source": "raw_design_unavailable"}
    return {**endpoint, "unprotected_source": source,
            "j_unprotected": endpoint["j"], "loss_unprotected": endpoint["loss"],
            "loss_public_unprotected": endpoint["loss_public"], "ruler_b_unprotected": endpoint["ruler_b"],
            "diverged_unprotected": endpoint["truth_diverged"], "design_failed_unprotected": endpoint["design_failed"]}

def finite_gain(value, plant):
    gain = np.asarray(value, dtype=np.float64)
    return gain.shape == plant.k_old.shape and bool(np.isfinite(gain).all())
