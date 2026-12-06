"""E10X step 1: seal training-estimated response and truth-free readings."""

import os

import numpy as np
import torch

from pde_control.control import array_digest
from pde_control.e9.l2.readings import predict_numpy
from pde_control.e10.controllers import fit_logged_old_gain, linear_policy
from pde_control.e10.ledger import utcnow
from pde_control.e10.models import load_model
from pde_control.e10.protocol import gain_design_failed
from pde_control.e10.readings import _ratio, _rollout

from .measure_io import (METHODS, check_roster, design_inputs, extract, load_case, load_original,
                         checked, output_path, read_json, roster_entry, seal)

SCHEMA = "e10x-free-measurement-v1"
RECIPE = {"bootstrap_seed": 440401, "bootstrap_replicates": 200, "ridge_fraction": 1e-12,
          "kappa_denominator_relative_se_max": .3, "kappa_dpc_near_threshold": .31,
          "rho_release_threshold": 1.}

class GraphResponse(torch.nn.Module):
    """Keep the original old-policy graph and replace the action response."""

    def __init__(self, proxy, old_gain, response):
        super().__init__()
        self.proxy = proxy
        exemplar = next(proxy.parameters(), None) if isinstance(proxy, torch.nn.Module) else None
        if exemplar is None and isinstance(proxy, torch.nn.Module):
            exemplar = next(proxy.buffers(), None)
        device = exemplar.device if exemplar is not None else None
        dtype = exemplar.dtype if exemplar is not None and exemplar.is_floating_point() else torch.float64
        old_gain, response = (torch.as_tensor(item, dtype=dtype, device=device) for item in (old_gain, response))
        if old_gain.ndim != 2 or old_gain.shape[::-1] != response.shape:
            raise ValueError("Expected an action-by-state old gain and a state-by-action response")
        self.register_buffer("old_gain", old_gain)
        self.register_buffer("response", response)

    def forward(self, state, action):
        old = state @ self.old_gain.T
        return self.proxy(state, old) + (action - old) @ self.response.T

def corrected_model(model, gain_old, response):
    return GraphResponse(model, gain_old, response).eval()

def _ridge(gram, cross, fraction):
    action_count = gram.shape[-1]
    ridge = fraction * np.trace(gram, axis1=-2, axis2=-1) / action_count
    valid = (ridge > 0) & np.isfinite(ridge) & np.isfinite(cross).all(axis=(-2, -1))
    result = np.full_like(cross, np.nan)
    if np.any(valid):
        result[valid] = np.linalg.solve((gram + ridge[..., None, None] * np.eye(action_count))[valid], cross[valid])
    return np.swapaxes(result, -1, -2), ridge

def response_bootstrap(residual, target, n_paths, steps, recipe):
    """Use additive trajectory statistics while preserving path resampling weights."""
    r = residual.reshape(n_paths, steps, -1)
    error = target.reshape(n_paths, steps, -1)
    grams = np.einsum("nsi,nsj->nij", r, r)
    cross = np.einsum("nsi,nsj->nij", r, error)
    center, ridge = _ridge(grams.sum(axis=0), cross.sum(axis=0), recipe["ridge_fraction"])
    rng = np.random.default_rng(recipe["bootstrap_seed"])
    weights = np.stack([np.bincount(rng.integers(n_paths, size=n_paths), minlength=n_paths)
                        for _ in range(recipe["bootstrap_replicates"])])
    sampled_gram = (weights @ grams.reshape(n_paths, -1)).reshape(-1, *grams.shape[1:])
    sampled_cross = (weights @ cross.reshape(n_paths, -1)).reshape(-1, *cross.shape[1:])
    boot, _ = _ridge(sampled_gram, sampled_cross, recipe["ridge_fraction"])
    valid = np.isfinite(boot).all(axis=(1, 2))
    return center, boot[valid], float(ridge), array_digest(weights)

def _linear_observation_control(q, residual, observed):
    design = np.column_stack((np.ones(len(q)), q, residual))
    coefficients, _, rank, singular = np.linalg.lstsq(design, observed, rcond=None)
    remainder = observed - design @ coefficients
    state_rms = float(np.sqrt(np.mean(np.square(remainder).sum(axis=1))))
    return {"information": "free", "rank": int(rank), "columns": design.shape[1],
            "singular_values": singular.tolist(), "residual_state_rms": state_rms,
            "response_coefficient": coefficients[-residual.shape[1]:].T.tolist(),
            "used_in_readings": False}

def _kappa(proxy, initials, old_gain, lr_gain, response, bootstrap):
    indices = np.array_split(np.argsort(np.linalg.norm(initials, axis=1), kind="stable"), 4)[3]
    q = initials[indices]
    old = q @ old_gain.T
    action = q @ lr_gain.T
    delta = action - old
    numerator = predict_numpy(proxy, q, action) - predict_numpy(proxy, q, old)
    reference = delta @ response.T
    denominator = np.square(reference).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        project = (numerator * reference).sum(axis=1) / denominator
        if len(bootstrap) > 1:
            sampled_norm = np.square(np.einsum("ia,boa->bio", delta, bootstrap)).sum(axis=-1)
            relative = sampled_norm.std(axis=0, ddof=1) / denominator
        else:
            relative = np.full_like(denominator, np.nan)
    mask = np.isfinite(project)
    se_mask = np.isfinite(relative)
    value = float(np.median(project[mask])) if np.any(mask) else None
    error = float(np.median(relative[se_mask])) if np.any(se_mask) else None
    return {"information": "free", "value": value, "defined": value is not None,
            "finite": int(mask.sum()), "total": len(q), "denominator_relative_se": error,
            "denominator_se_finite": int(se_mask.sum()), "q4_indices": indices.tolist()}

def _gain(design, shape):
    if gain_design_failed(design):
        return None
    gain = np.asarray(design["gain"], dtype=np.float64)
    if gain.shape != shape:
        raise ValueError("The original natural policy does not have its registered coordinates")
    return gain

def _policy_readouts(corrected, gain_old, eligible, gains, initials, q_cost, r_cost, horizon, threshold):
    old_cost = None
    result = {}
    if corrected is not None:
        old_cost, _ = _rollout(corrected, linear_policy(gain_old), initials, q_cost, r_cost, horizon)
    for method, gain in gains.items():
        candidate = None
        if corrected is not None and gain is not None:
            candidate, _ = _rollout(corrected, linear_policy(gain), initials, q_cost, r_cost, horizon)
        rho = _ratio(candidate, old_cost) if candidate is not None else None
        release = bool(eligible and rho is not None and rho < threshold)
        status = "original_design_unavailable" if gain is None else ("complete" if rho is not None else "undefined")
        result[method] = {"information": "free", "rho": rho, "release": release,
                          "decision": "release" if release else "retain_old", "status": status,
                          "old_cost": float(old_cost) if old_cost is not None and np.isfinite(old_cost) else None,
                          "candidate_cost": float(candidate) if candidate is not None and np.isfinite(candidate) else None}
    return result

def calculate(spec, case, pins, bundle, member_path, train_path, design, device):
    recipe = spec["measurement"]
    if any(recipe.get(key) != value for key, value in RECIPE.items()):
        raise ValueError("The E10X numerical settings differ from the measurement protocol")
    identity = case["identity"]
    train = bundle["datasets"]["train"]
    with np.load(train_path, allow_pickle=False) as archive:
        q, a, y = (archive[key] for key in ("q", "a", "y"))
    initials, q_cost, r_cost, horizon = design
    shape = (len(r_cost), len(q_cost))
    if (q.shape != y.shape or a.shape != (len(q), shape[0]) or q.shape != (len(q), shape[1])
            or train["n_paths"] * train["steps"] != train["rows"] or train["rows"] != len(q)
            or len(q) != 10_000 or not all(item.dtype == np.float64 for item in (q, a, y))
            or (train["n_paths"], train["steps"]) != ((100, 100) if identity["tier"].startswith("LOG") else (1000, 10))):
        raise ValueError("Training arrays do not match the original E10 path-major layout")
    gains = {method: _gain(case["designs"][method], shape) for method in METHODS}
    original_d0 = (case["original_d0"] or {}).get("status", "unavailable")
    baseline = None
    failure = None
    response, bootstrap, old_gain, ridge, draw_hash = None, None, None, None, None
    corrected = None
    kappa = {"information": "free", "value": None, "defined": False, "denominator_relative_se": None,
             "finite": 0, "total": len(initials) // 4}
    if not all(np.isfinite(matrix).all() for matrix in (q, a, y)):
        failure = "nonfinite_training_observations"
    else:
        try:
            old_gain = fit_logged_old_gain(q, a, identity["platform"])
        except (ValueError, np.linalg.LinAlgError):
            failure = "training_old_gain_unidentified"
    if old_gain is not None:
        old_action = q @ old_gain.T
        residual = a - old_action
        baseline = _linear_observation_control(q, residual, y)
        if member_path is None:
            failure = "original_model_unavailable"
        else:
            proxy = load_model(member_path, actions=shape[0], device=device)
            graph = predict_numpy(proxy, q, old_action, batch=256)
            if not np.isfinite(graph).all():
                failure = "nonfinite_training_proxy_graph"
            else:
                response, bootstrap, ridge, draw_hash = response_bootstrap(
                    residual, y - graph, train["n_paths"], train["steps"], recipe)
                if not np.isfinite(response).all():
                    response = None
                    failure = "training_response_unidentified"
                else:
                    corrected = corrected_model(proxy, old_gain, response)
                    if gains["LR"] is not None:
                        kappa = _kappa(proxy, initials, old_gain, gains["LR"], response, bootstrap)
    relative_se = kappa["denominator_relative_se"]
    if original_d0 != "complete":
        reason = f"original_d0_{original_d0}"
    elif failure is not None:
        reason = failure
    elif gains["LR"] is None:
        reason = "original_lr_design_unavailable"
    elif not kappa["defined"] or relative_se is None:
        reason = "kappa_or_denominator_uncertainty_unresolved"
    elif relative_se > recipe["kappa_denominator_relative_se_max"]:
        reason = "kappa_denominator_relative_se_exceeds_limit"
    else:
        reason = None
    eligible = reason is None
    near = kappa["value"] >= recipe["kappa_dpc_near_threshold"] if eligible else None
    policy = _policy_readouts(corrected, old_gain, eligible, gains, initials, q_cost, r_cost, horizon,
                              recipe["rho_release_threshold"])
    boot_count = len(bootstrap) if bootstrap is not None else 0
    return {"schema": SCHEMA, "information": "free", **identity, "sigma": bundle["metadata"]["sigma"],
            "created_at_utc": utcnow(), "device": device, "inputs": pins,
            "original_d0_status": original_d0, "response_failure": failure, "kappa": kappa,
            "eligibility": {"eligible": eligible, "reason": reason}, "dpc_near_prediction": near,
            "policies": policy, "linear_observation_control": baseline,
            "sealed_response": {"G": response.tolist() if response is not None else None,
                                "estimated_old_gain": old_gain.tolist() if old_gain is not None else None,
                                "G_standard_error": bootstrap.std(axis=0, ddof=1).tolist() if boot_count > 1 else None,
                                "ridge": ridge, "n_trajectories": train["n_paths"], "steps": train["steps"],
                                "n_rows": train["rows"], "bootstrap_seed": recipe["bootstrap_seed"],
                                "bootstrap_replicates": recipe["bootstrap_replicates"],
                                "bootstrap_finite": boot_count, "bootstrap_weights_sha256": draw_hash},
            "ope_design_horizon": horizon}

def measure(spec_path, spec_sha, case_path, inputs, inputs_sha, device, out, *, unit_dir=None, case_sha=None):
    out = output_path(out)
    if unit_dir is not None:
        spec_file, _ = checked({"path": spec_path, "sha256": spec_sha})
        release = read_json(spec_file)["e10_registration_sha256"]
        extract(unit_dir, release, inputs, inputs_sha, case_path)
    elif case_sha is None:
        raise ValueError("Supply the original unit directory or the independently verified design-only case SHA256")
    spec, case, pins = load_case(spec_path, spec_sha, case_path)
    if case_sha is not None and case_sha != pins["case"]["sha256"]:
        raise ValueError("The design-only case differs from its independently verified SHA256")
    roster, pins["roster"] = roster_entry(inputs, inputs_sha, case["identity"], release=case["release"],
                                         machine=pins["spec"], text=pins["text_spec"])
    if pins["roster"] != case["roster"] or roster["assignment"] != case["binding"]["assignment"]:
        raise ValueError("The extracted design is bound to a different E10X roster")
    bundle, _, member_path, train_path = load_original(case, pins)
    check_roster(roster, {"bundle": pins["bundle"]})
    check_roster(roster, {key: pins[key] for key in ("fit", "train", "member0") if key in pins}, required=False)
    design = design_inputs(spec, case["identity"]["platform"], pins)
    if out.exists():
        stored = read_json(out)
        if (stored["schema"] != SCHEMA or stored["inputs"] != pins or stored["device"] != device
                or any(stored[key] != value for key, value in case["identity"].items())):
            raise ValueError("The existing E10X readout binds different inputs or a different device")
        return out
    torch.set_num_threads(int(os.environ.get("PDE_E10_THREADS", "1")))
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    result = calculate(spec, case, pins, bundle, member_path, train_path, design, device)
    return seal(out, result)
