"""A-prime scientific adapter over the unchanged E10 and E10X kernels."""

import numpy as np

from pde_control.e10 import protocol
from pde_control.e10.controllers import design_dpc, design_lr, fit_logged_old_gain
from pde_control.e10.platforms import design_initial
from pde_control.e10.platforms.references import inputs
from pde_control.e10.readings import (
    d0, lcons, measure_e1, measure_e10, measure_ensemble, measure_ensemble_action, measure_pe,
    observed_e10, predict_numpy, truth_readings,
)
from pde_control.e10x.measure import RECIPE, _gain, _kappa, _policy_readouts, corrected_model, response_bootstrap

from .ledger import CORRECTED, METHODS, NATURAL

def estimate_response(proxy, q, a, y, *, platform, n_paths, steps):
    """Estimate the free Khat/G pair before reading any controller gain."""
    if (any(x.dtype != np.float64 or x.ndim != 2 for x in (q, a, y)) or q.shape != y.shape or
            len(q) != len(a) or len(q) != n_paths * steps):
        raise ValueError("E11 estimate requires float64, path-major training transitions")
    khat = response = ridge = weight_hash = None
    reason = None
    bootstrap = np.empty((0, q.shape[1], a.shape[1]), dtype=np.float64)
    if not all(np.isfinite(x).all() for x in (q, a, y)):
        reason = "nonfinite_training_observations"
    else:
        try:
            khat = fit_logged_old_gain(q, a, platform)
        except (ValueError, np.linalg.LinAlgError):
            reason = "training_old_gain_unidentified"
    if khat is not None:
        if proxy is None:
            reason = "original_model_unavailable"
        else:
            old = q @ khat.T
            graph = predict_numpy(proxy, q, old, batch=256)
            if np.isfinite(graph).all():
                response, bootstrap, ridge, weight_hash = response_bootstrap(a - old, y - graph, n_paths, steps, RECIPE)
                if not np.isfinite(response).all():
                    response, reason = None, "training_response_unidentified"
            else:
                reason = "nonfinite_training_proxy_graph"
    return ({"information": "free", "estimated_old_gain": khat, "G": response,
             "G_standard_error": bootstrap.std(axis=0, ddof=1) if len(bootstrap) > 1 else None,
             "ridge": ridge, "n_trajectories": n_paths, "steps": steps, "n_rows": len(q),
             "bootstrap_seed": RECIPE["bootstrap_seed"], "bootstrap_replicates": RECIPE["bootstrap_replicates"],
             "bootstrap_finite": len(bootstrap), "bootstrap_weights_sha256": weight_hash,
             "response_failure": reason}, bootstrap)

def score_d0(proxy, data, khat):
    if proxy is None:
        return {"information": "free", "status": "unavailable", "value": None}
    holdout = data.validation
    paths = data.paths if data.paths is not None else np.arange(len(holdout.q)).reshape(-1, holdout.steps)
    return d0(proxy, holdout.q, holdout.a, holdout.y, paths, estimated_old_gain=khat)

def identify(proxy, estimate, bootstrap, natural_lr, initials, shape):
    """Apply the frozen E10X abstention and kappa thresholds after natural seals."""
    gain = _gain(natural_lr, shape)
    old, response = (estimate[key] for key in ("estimated_old_gain", "G"))
    kappa = {"information": "free", "value": None, "defined": False, "denominator_relative_se": None,
             "finite": 0, "total": len(initials) // 4}
    if proxy is not None and old is not None and response is not None and gain is not None:
        kappa = _kappa(proxy, initials, np.asarray(old), gain, np.asarray(response), bootstrap)
    status = estimate["D0"]["status"]
    reason = estimate["response_failure"]
    if status != "complete":
        reason = f"original_d0_{status}"
    elif reason is None:
        if gain is None:
            reason = "original_lr_design_unavailable"
        elif not kappa["defined"] or kappa["denominator_relative_se"] is None:
            reason = "kappa_or_denominator_uncertainty_unresolved"
        elif kappa["denominator_relative_se"] > RECIPE["kappa_denominator_relative_se_max"]:
            reason = "kappa_denominator_relative_se_exceeds_limit"
    return {"information": "free", "kappa": kappa, "eligibility": {"eligible": reason is None, "reason": reason},
            "dpc_near_prediction": (kappa["value"] >= RECIPE["kappa_dpc_near_threshold"] if reason is None else None)}

def model_with_response(proxy, estimate):
    if proxy is None or estimate["estimated_old_gain"] is None or estimate["G"] is None:
        return None
    return corrected_model(proxy, estimate["estimated_old_gain"], estimate["G"])

def design_required(method, sigma, estimate, eligibility):
    if method in NATURAL or eligibility["eligible"]:
        return True
    return method == "corrected_LR" and sigma > 0 and estimate["G"] is not None

def controller_design(method, proxy, plant, gate, states, estimate, *, seed, device, checkpoint, binding):
    """Run the inherited design without changing the solver or protection."""
    if proxy is None:
        return {"status": "training_nonfinite", "gain": None, "design_attempted": True}
    if method.endswith("LR"):
        if estimate["estimated_old_gain"] is None:
            return {"status": "logged_old_gain_unidentified", "gain": None, "design_attempted": True}
        result, = design_lr([proxy], plant, [states], [estimate["estimated_old_gain"]], device="cpu")
        return {**result, "device": "cpu", "design_attempted": True}
    terminal, spec = inputs(plant, "DPC", gate["terminal"])
    result, = design_dpc([proxy], plant, design_initial(plant), terminal, spec=spec, seeds=[seed],
                         device=device, checkpoint=checkpoint, binding=binding)
    return {**result, "optimization_seed": seed, "device": device, "design_attempted": True}

def predicted_ratios(proxy, estimate, eligibility, designs, initials, q_cost, r_cost, horizon):
    """Use the E10X finite-horizon OPE ratio for every sealed candidate."""
    corrected = model_with_response(proxy, estimate)
    old = estimate["estimated_old_gain"]
    gains = {method: _gain(design, (len(r_cost), len(q_cost))) for method, design in designs.items()}
    reads = _policy_readouts(corrected, np.asarray(old) if old is not None else None, eligibility["eligible"],
                             gains, initials, q_cost, r_cost, horizon, RECIPE["rho_release_threshold"])
    return {method: {"value": row["rho"] if row["rho"] is not None and np.isfinite(row["rho"]) else None,
                     "status": row["status"] if row["rho"] is None or np.isfinite(row["rho"]) else "undefined",
                     "information": "free", "old_cost": row["old_cost"], "candidate_cost": row["candidate_cost"]}
            for method, row in reads.items()}

def common_readings(members, data, estimate, natural_lr, ident, shape):
    readings = {"D0": estimate["D0"], "kappa": ident["kappa"], "eligibility": ident["eligibility"],
                "dpc_near_prediction": ident["dpc_near_prediction"], "information": "free"}
    if not members or members[0] is None:
        return readings
    q, a, y = data.validation.q, data.validation.a, data.validation.y
    paths = data.paths
    if paths is None:
        e10 = measure_e10(members[0], q, a, y, n_paths=data.validation.n_paths, steps=data.validation.steps)
    else:
        e10 = observed_e10(members[0], q, a, y, paths)
    consistency = lcons(members[0], data.log)
    readings.update(e1=measure_e1(members[0], q, a, y), e10=e10, PE=measure_pe(data.train.q, data.train.a),
                    L_cons={"value": consistency, "information": "free",
                            "status": "complete" if consistency is not None else "undefined"})
    if len(members) == 5 and all(model is not None for model in members):
        readings["ens_log"] = measure_ensemble(members, q, a, y)
        readings["ens_act"] = measure_ensemble_action(members, q, a, khat=estimate["estimated_old_gain"],
                                                       gain=_gain(natural_lr, shape))
    return readings

def decisions(config, designs, common, readings, digest):
    """Seal all prospective rules and the exact controller reading payloads."""
    eligible = common["eligibility"]["eligible"]
    valid = {method: not protocol.gain_design_failed(designs[method]) for method in METHODS}

    def value(method):
        row = readings[method]["rho"]
        return row["value"] if row["status"] == "complete" else None

    def approved(row, cutoff, direction="larger"):
        return protocol.approved(row.get("value"), cutoff, status=row.get("status", "undefined"), direction=direction)

    def choice(method):
        return method if (eligible and valid[method] and approved(readings[method]["rho"], 1.)) else "old"

    def best(methods):
        candidates = [(value(m), index, m) for index, m in enumerate(methods) if choice(m) != "old"]
        return min(candidates)[2] if candidates else "old"

    d0_gate = approved(common.get("D0", {}), config["d0_threshold"])
    lcons_gate = approved(common.get("L_cons", {}), config["lcons_threshold"])
    policy = {"rho_LR": choice("LR"), "debiased_LR": choice("corrected_LR"), "rho_DPC": choice("DPC"),
              "rho_best": best(NATURAL), "debiased_DPC": choice("corrected_DPC"),
              "debiased_best": best(CORRECTED), "D0_LR": "LR" if valid["LR"] and d0_gate else "old",
              "unchecked_corrected_LR": "corrected_LR" if valid["corrected_LR"] else "old"}
    rules = {key: {"deploy": method, "information": "free", "reason": None if method != "old" else
                   ("abstention" if not eligible and key not in {"D0_LR", "unchecked_corrected_LR"}
                    else "rule_not_satisfied")} for key, method in policy.items()}
    lr = {**common, **readings["LR"]}
    practice = {name: valid["LR"] and approved(lr.get(name, {}), -cutoff if name == "PE" else cutoff,
                                               "smaller" if name == "PE" else "larger")
                for name, cutoff in config["practical_thresholds"].items()}
    e10 = {"D0_LR_release": d0_gate and valid["LR"], "composite_LR_release": d0_gate and lcons_gate and valid["LR"],
           "composite_DPC_release": d0_gate and lcons_gate and valid["DPC"],
           "action_ensemble_LR_release": practice.get("ens_act", False), "practical_LR_release": practice,
           "natural_release": {m: {key: valid[m] and approved(readings[m].get(key, {}), 1.)
                                  for key in ("ope_design", "ope_cross", "lstd", "nn_fqe")} for m in NATURAL},
           "unavailable_uses_old": True}
    return {"information": "free", "rules": rules, "e10": e10,
            "controller_reading_sha256": {m: digest(readings[m]) for m in METHODS}}

def diagnostics(proxy, estimate, natural_lr, plant):
    initial = design_initial(plant)
    gain = _gain(natural_lr, plant.k_old.shape)
    unavailable = {"value": None, "finite": 0, "total": len(initial) // 4, "information": "truth"}
    result = {"information": "truth", "c": unavailable, "state_error": unavailable, "corrected_c": unavailable}
    if proxy is None:
        return result
    use = plant.k_old if gain is None else gain
    kwargs = {"true_old_gain": plant.k_old, "lr_gain": use}
    natural = truth_readings(proxy, plant.true_step, initial, **kwargs)
    result["state_error"] = natural["state_error"]
    if gain is not None:
        result["c"] = natural["c"]
        corrected = model_with_response(proxy, estimate)
        if corrected is not None:
            result["corrected_c"] = truth_readings(corrected, plant.true_step, initial, **kwargs)["c"]
    return result
