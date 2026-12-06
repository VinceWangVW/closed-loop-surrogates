"""Prespecified descriptive tables, independent of the primary verdicts."""
from __future__ import annotations

from collections import Counter, defaultdict

from scipy.stats import spearmanr

from .claims import finite, recorded_release
from .statistics import stratified_auc


def _groups(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(field) for field in fields)].append(row)
    return groups


def ruler_a(row):
    if row.get("design_failed") is True:
        return "old_policy_tie"
    if row.get("ruler_a"):
        return row["ruler_a"]
    j, old = row.get("j"), row.get("j_old")
    ref = row.get("lr_method_j_ref") if row["controller"] == "LR" else row.get("j_ref")
    if (row.get("truth_diverged", row.get("diverged")) is True
            or (finite(j) and finite(old) and old > 0 and j / old >= 1 - 1e-10)):
        return "harmful"
    if all(finite(v) for v in (j, old, ref)) and old > 0:
        return "near_optimal" if (j - ref) / old <= .05 + 1e-10 else "safe_suboptimal"
    return None


def _released(row, field, cutoff):
    value = row.get(field)
    return row.get("design_failed") is not True and finite(value) and cutoff is not None and value < cutoff


def gate_descriptions(a, config):
    rules = [
        ("ens_act_lr", "LR", "ens_act", config["practical_thresholds"].get("ens_act")),
        ("composite_dpc", "DPC", "composite_risk", 1.),
        *((f"{field}_natural", method, field, 1.)
          for method in ("LR", "DPC", "MPC") for field in ("ope_design", "ope_cross", "lstd", "nn_fqe")),
    ]
    result = []
    for (platform, backbone, tier, method), group in _groups(a, "platform", "backbone", "tier", "controller").items():
        for rule, controller, field, cutoff in rules:
            if controller != method:
                continue
            sealed = {"ens_act_lr": "action_ensemble_LR_release", "composite_dpc": "composite_DPC_release"}.get(rule)
            natural = rule.endswith("_natural")
            if not any(row.get(field) is not None or (sealed and type(row.get(sealed)) is bool)
                       or (natural and field in (row.get("natural_release") or {}).get(method, {})) for row in group):
                continue
            evaluated = [row for row in group if finite(row.get("loss_public"))]
            released = [row for row in evaluated if recorded_release(row, sealed,
                (row.get("natural_release") or {}).get(method, {}).get(field, _released(row, field, cutoff))
                if natural else _released(row, field, cutoff))]
            deployment = len(evaluated) - len(released) + sum(row["loss_public"] for row in released)
            result.append(dict(platform=platform, backbone=backbone, tier=tier, controller=method,
                               rule=rule, n=len(evaluated), cutoff=cutoff, released=len(released),
                               harmful=sum(row.get("harmful") is True for row in released),
                               mean_loss_public=deployment / len(evaluated) if evaluated else None))
    return result


def released_pairs(a, config, *, route):
    counts = defaultdict(Counter)
    comparator = "MPC" if route == "mpc" else "DPC"
    lr_field = "j_mpc64" if comparator == "MPC" else "j"
    for group in _groups(a, "platform", "backbone", "unit_id").values():
        methods = {row["controller"]: row for row in group}
        lr = methods.get("LR")
        if not lr or not recorded_release(lr, "D0_LR_release", _released(lr, "D0_risk", config["d0_threshold"])):
            continue
        if comparator == "MPC" and (lr["backbone"] != "FNO" or lr["platform"] == "P1"):
            continue
        key = lr["platform"], lr["backbone"], lr["tier"], comparator
        counts[key]["lr_released"] += 1
        alternate = methods.get(comparator)
        if not alternate:
            continue
        counts[key]["comparator_present"] += 1
        counts[key]["comparator_design_failed"] += alternate.get("design_failed") is True
        j_lr, j_alternate = lr.get(lr_field), alternate.get("j")
        if finite(j_lr) and finite(j_alternate):
            counts[key]["paired_same_bank"] += 1
            counts[key]["lower"] += int(j_alternate < j_lr)
    return [dict(platform=p, backbone=b, tier=t, comparator=c, lr_released=n["lr_released"],
                 comparator_present=n["comparator_present"], comparator_design_failed=n["comparator_design_failed"],
                 paired_same_bank=n["paired_same_bank"], lower=n["lower"],
                 fraction=n["lower"] / n["paired_same_bank"] if n["paired_same_bank"] else None)
            for (p, b, t, c), n in counts.items()]


def lstd_tables(a):
    groups = _groups([r for r in a if r["controller"] in ("LR", "DPC")], "backbone", "tier", "controller")
    invalid = []
    for (backbone, tier, controller), group in groups.items():
        measured = [r for r in group if r.get("lstd_status") is not None or r.get("lstd") is not None]
        invalid_count = sum(not finite(r.get("lstd")) for r in measured)
        invalid.append(dict(backbone=backbone, tier=tier, controller=controller, planned=len(group),
                            attempted=len(measured), invalid=invalid_count,
                            invalid_rate=invalid_count / len(measured) if measured else None))
    sensitivity = []
    for controller in ("LR", "DPC"):
        group = [r for r in a if r["controller"] == controller and r["platform"] in ("P2", "P3", "P4")]
        for label, view in (("all", group), ("without_unet", [r for r in group if r["backbone"] != "U-Net"])):
            paired = [r for r in view if r.get("D0_risk") is not None and r.get("lstd") is not None]
            d0, lstd = (stratified_auc(paired, reading) for reading in ("D0_risk", "lstd"))
            difference = d0["auc"] - lstd["auc"] if d0["auc"] is not None and lstd["auc"] is not None else None
            sensitivity.append(dict(controller=controller, scope=label, d0_auc=d0["auc"], lstd_auc=lstd["auc"],
                                    auc_difference=difference, matched_pairs=d0["n_pairs"],
                                    mixed_layers=d0["mixed_layers"]))
    return invalid, sensitivity


def rank_and_auc(a):
    result = []
    for (platform,), rows in _groups([r for r in a if r["controller"] == "DPC"], "platform").items():
        nonnear = [{**r, "non_near": r["ruler_b"] != "near_optimal"} for r in rows if r.get("ruler_b")]
        result.append(dict(platform=platform, statistic="l_cons_auc_non_near_dpc",
                           **stratified_auc(nonnear, "L_cons", label="non_near")))
        for name, x, y in (("d0_c", "D0_risk", "c"), ("l_cons_state_error", "L_cons", "state_error")):
            pairs = [(r[x], r[y]) for r in rows if finite(r.get(x)) and finite(r.get(y))]
            rho = None
            if len(pairs) >= 2:
                xs, ys = zip(*pairs)
                if len(set(xs)) > 1 and len(set(ys)) > 1:
                    rho = float(spearmanr(xs, ys).statistic)
            result.append(dict(platform=platform, statistic=name, n=len(pairs), spearman=rho))
    return result


def tables(raw_a, a, b, c, config, *, route):
    endpoints, failures = [], []
    for experiment, source in zip("ABC", (a, b, c)):
        for row in source:
            ruler_b = row.get("ruler_b")
            l_fixed = ("near_optimal" if row["loss"] <= .1 else "safe_suboptimal") if finite(row.get("loss")) else None
            if ruler_b in ("harmful", "old_policy_tie"):
                l_fixed = ruler_b
            endpoints.append({"experiment": experiment, **{key: row.get(key) for key in
                ("unit_id", "platform", "backbone", "tier", "controller", "arm", "dose", "design_failed",
                 "j_unprotected", "loss_unprotected", "loss_public_unprotected", "ruler_b_unprotected",
                 "diverged_unprotected", "design_failed_unprotected", "lr_method_j_ref",
                 "lr_method_relative_excess", "lr_method_partition", "same_data_ls_status",
                 "same_data_ls_relative_holdout_error", "same_data_ls_action_error")},
                 "ruler_a": ruler_a(row), "ruler_b": ruler_b, "fixed_loss_partition": l_fixed})
        for (p, arch, tier, method), group in _groups(source, "platform", "backbone", "tier", "controller").items():
            failures.append(dict(experiment=experiment, platform=p, backbone=arch, tier=tier, controller=method,
                                 planned=len(group), design_failed=sum(r.get("design_failed") is True for r in group),
                                 c_missing_lr_design=sum(r.get("c_unavailable_lr_design") is True for r in group)))
    invalid, sensitivity = lstd_tables(a)
    return {
        "design_failure_counts": (failures, ("experiment", "platform", "backbone", "tier", "controller")),
        "endpoints_descriptive": (endpoints, ("experiment", "unit_id", "ruler_a", "ruler_b", "fixed_loss_partition")),
        "gate_rules_descriptive": (gate_descriptions(a, config), ("platform", "backbone", "tier", "rule")),
        "released_cost_pairs": (released_pairs(raw_a, config, route=route), ("platform", "backbone", "tier", "comparator")),
        "lstd_invalidity": (invalid, ("backbone", "tier", "controller", "attempted", "invalid")),
        "lstd_unet_sensitivity": (sensitivity, ("controller", "scope", "auc_difference")),
        "rank_and_lcons": (rank_and_auc(a), ("platform", "statistic")),
        "stage0_pessimism_frontier": (config.get("lambda_frontier", []), ("lambda", "n", "harmful", "average_loss")),
    }
