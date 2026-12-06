"""E10 pre-registration analysis over normalized unit and measurement rows."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math

import numpy as np

from .statistics import (
    OrdinalConvergenceError,
    balanced_accuracy, cluster_resamples, exact_page, exact_sign, exact_signed_sum,
    order_interval, ordinal_fit, ordinal_predict, percentile_ci, precision_upper,
    sigma_trend, stratified_auc,
)

PASS, FAIL, UNKNOWN = "预注册检验通过", "未通过", "不能判定"
PLATFORMS = ("P1", "P2", "P3", "P4")
BACKBONES = ("DeepONet", "FNO", "U-Net")
PRACTICAL = ("e1", "e10", "ens_log", "ens_rollout", "ope_design", "ope_cross",
             "lstd", "nn_fqe", "action_deviation", "PE")
# C3.1 needs a portable release cutoff. Neural FQE remains a C2.2 reading.
MITIGATION_PRACTICAL = tuple(name for name in PRACTICAL if name != "nn_fqe")
MPC_PRACTICAL = ("e1", "e10", "ens_log", "ens_rollout", "ope_design", "action_deviation", "PE")
CLASSES = {"harmful": 0, "old_policy_tie": 1, "safe_suboptimal": 1, "near_optimal": 2}


def normalize_design_outcomes(rows):
    """Carry distinct scientific design failures onto the deployment baseline."""
    groups = defaultdict(list)
    for row in rows:
        status = row.get("design_status") or ""
        if (row.get("design_failed") is True or status in {"scientific_failure", "dare_no_stable_solution"}
                or status.startswith(("nonfinite_dpc_", "nonfinite_mpc_", "nonfinite_lr_"))):
            row.update(design_failed=True, loss_public=1., harmful=False, ruler_b="old_policy_tie")
            if finite(row.get("j_old")):
                row["j"] = row["j_old"]
        groups[tuple(row.get(k) for k in ("platform", "backbone", "unit_id", "arm", "dose"))].append(row)
    for group in groups.values():
        if any(r["controller"] == "LR" and r.get("design_failed") is True for r in group):
            for row in group:
                row.update(c=None, c_score=None, c_unavailable_lr_design=True)


def recorded_release(row, field, calculated, *, reading=None):
    """Prefer the sealed free decision; legacy rehearsals can derive it."""
    if row.get("design_failed") is True:
        return False
    value = row.get(field)
    if reading is not None:
        value = value.get(reading) if isinstance(value, dict) else None
    return value if type(value) is bool else bool(calculated)


def verdict(valid, passed):
    return (PASS if passed else FAIL) if valid else UNKNOWN


def finite(value):
    return value is not None and np.isfinite(value)


def claim(code, scope, valid, passed, *, stats, reason=None, line="main"):
    return {"claim": code, "scope": scope, "line": line, "status": verdict(valid, passed),
            "valid": bool(valid), "reason": reason if not valid else None, **stats}


def _keyed(rows, *fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[field] for field in fields)].append(row)
    return out


def _value(row, key):
    value = row.get(key)
    return value if finite(value) else None


def _ordered(row):
    return CLASSES.get(row.get("ruler_b"))


def _features(row, fields):
    return [row.get(name) for name in fields]


def _eligible(rows, fields):
    return [row for row in rows if _ordered(row) is not None
            and all(finite(value) for value in _features(row, fields))]


def _cross_validate(rows, fields, holdout):
    groups = _keyed(rows, holdout)
    if len(groups) < 2:
        return dict(ba=None, accuracy=None, n=0)
    labels, predictions, heldout = [], [], []
    for group, test in groups.items():
        train = [row for other, pool in groups.items() if other != group for row in pool]
        try:
            fit = ordinal_fit([_features(row, fields) for row in train], [_ordered(row) for row in train])
        except OrdinalConvergenceError as error:
            return dict(ba=None, accuracy=None, n=len(rows), fit_error=f"{holdout}={group[0]}: {error}")
        pred, score = ordinal_predict(fit, [_features(row, fields) for row in test])
        predictions.extend(pred)
        labels.extend(_ordered(row) for row in test)
        heldout.extend({**row, "actual_near": _ordered(row) == 2, "predicted_near": estimate == 2,
                        "mediator_location": value}
                       for row, estimate, value in zip(test, pred, score))
    y, pred = np.asarray(labels), np.asarray(predictions)
    return dict(ba=balanced_accuracy(y == 2, pred == 2),
                accuracy=float(np.mean(y == pred)), n=len(y), heldout=heldout)


def _discordant_order(rows, field, label, *, greater_predicts=True):
    attempts = correct = ties = 0
    for group in _keyed(rows, "cluster_id").values():
        for left, right in combinations(group, 2):
            if left["backbone"] == right["backbone"] or not all(
                r.get(label) is not None and r.get(field) is not None for r in (left, right)
            ) or left[label] == right[label]:
                continue
            attempts += 1
            direction = 1 if (left[label] > right[label]) == greater_predicts else -1
            first, second = left[field], right[field]
            if first == second or abs(first - second) < 1e-10:
                ties += 1
            else:
                correct += int((first > second) == (direction > 0))
    return {"discordant_pairs": attempts, "ordered_correctly": correct, "score_ties": ties,
            "pair_accuracy": (correct + .5 * ties) / attempts if attempts else None}


def c11(rows, *, replicates, method="DPC"):
    out, mappings = [], {}
    for p in PLATFORMS:
        pool = [row for row in rows if row["platform"] == p]
        fields = ("c_score",) if p == "P1" else ("c_score", "state_error")
        if method == "MPC":
            mpc = _eligible([row for row in pool if row["controller"] == "MPC" and row["backbone"] == "FNO"], fields)
            if mpc:
                nmpc_near = sum(_ordered(row) == 2 for row in mpc)
                mpc_valid = nmpc_near >= 5 and len(mpc) - nmpc_near >= 5
                fit_mpc = _cross_validate(mpc, fields, "cluster_id")
                out.append(claim("C1.1", p, mpc_valid and fit_mpc["ba"] is not None,
                                 fit_mpc["ba"] is not None and fit_mpc["ba"] >= .8,
                                 stats={**{k: v for k, v in fit_mpc.items() if k != "heldout"},
                                        "near": nmpc_near, "non_near": len(mpc) - nmpc_near},
                                 reason=fit_mpc.get("fit_error") or "近最优和非近最优须各有5例",
                                 line="MPC_FNO"))
            continue
        dpc = _eligible([row for row in pool if row["controller"] == "DPC"], fields)
        classes = np.array([_ordered(row) for row in dpc])
        n_near, n_non = int((classes == 2).sum()), int((classes != 2).sum())
        cv = _cross_validate(dpc, fields, "cluster_id")
        class_tiers = [{row["tier"] for row in dpc if (_ordered(row) == 2) == near} for near in (True, False)]
        design = (_cross_validate(dpc, fields, "tier") if min(map(len, class_tiers)) >= 2
                  else dict(ba=None, accuracy=None, n=0))
        ok = n_near >= 10 and n_non >= 10 and cv["ba"] is not None
        ranking = _discordant_order(
            [{**r, "partition": _ordered(r)} for r in dpc], "c_score", "partition")
        cv_rows = cv.pop("heldout", [])
        ba_ci = (percentile_ci(balanced_accuracy([r["actual_near"] for r in draw],
                                                 [r["predicted_near"] for r in draw])
                               for draw in cluster_resamples(cv_rows, replicates=replicates))
                 if ok else (None, None))
        auc = stratified_auc(cv_rows, "mediator_location", label="actual_near")
        full_fit_error = None
        if ok and cv["ba"] >= .8:
            try:
                mappings[p] = (fields, ordinal_fit([_features(row, fields) for row in dpc], classes))
            except OrdinalConvergenceError as error:
                full_fit_error = str(error)
        valid = ok and full_fit_error is None
        out.append(claim("C1.1", p, valid, valid and cv["ba"] >= .8,
                         reason=full_fit_error or cv.get("fit_error") or "近最优和非近最优须各有10例",
                         stats=dict(n=len(dpc), near=n_near, non_near=n_non,
                                    missing_c_lr_design=sum(r["controller"] == "DPC" and
                                        r.get("c_unavailable_lr_design") is True for r in pool),
                                    cluster_holdout_ba=cv["ba"], cluster_holdout_ba_low=ba_ci[0],
                                    cluster_holdout_ba_high=ba_ci[1], data_design_holdout_ba=design["ba"],
                                    data_design_holdout_unavailable_reason=design.get("fit_error"),
                                    three_class_accuracy=cv["accuracy"], auc_heldout=auc["auc"] if
                                    auc["mixed_layers"] >= 3 else None, auc_mixed_layers=auc["mixed_layers"],
                                    cross_backbone_c_score=ranking)))
        for field in ("c_score", "state_error") if p != "P1" else ():
            single = _eligible(dpc, (field,))
            result = _cross_validate(single, (field,), "cluster_id")
            out.append(claim("C1.1", p, result["ba"] is not None, result["ba"] is not None and result["ba"] >= .8,
                             reason=result.get("fit_error"),
                             stats={k: v for k, v in result.items() if k != "heldout"}, line=f"{field}_alone"))
    return out, mappings


def _predict(mappings, row):
    if row["platform"] not in mappings:
        return None, None
    fields, fit = mappings[row["platform"]]
    x = _features(row, fields)
    if not all(finite(v) for v in x):
        return None, None
    pred, location = ordinal_predict(fit, [x])
    return int(pred[0]), float(location[0])


def c12_and_c21(a, b, mappings, *, replicates):
    out, fractions = [], []
    dpc = [r for r in b if r["controller"] == "DPC"]
    anchors = {r["platform"]: r for r in dpc if r["arm"] == "full" and r["backbone"] == "truth"}
    for p in PLATFORMS:
        for backbone in BACKBONES[:2]:
            pool = [r for r in dpc if r["platform"] == p and r["backbone"] == backbone]
            groups = _keyed(pool, "cluster_id")
            eligible = []
            candidates = returns = same = near = status_up = response_up = 0
            for (cluster,), rows in groups.items():
                arms = {r["arm"]: r for r in rows if r["arm"] != "dose"}
                if not {"natural", "repair_response", "repair_state"}.issubset(arms):
                    continue
                orig, resp, state = (arms[k] for k in ("natural", "repair_response", "repair_state"))
                origin = _ordered(orig)
                valid = all(_ordered(r) is not None for r in (orig, resp, state))
                if not valid:
                    continue
                eligible.append((orig, resp, state))
                near += _ordered(resp) == 2
                same += _ordered(state) == origin
                response_up += _ordered(resp) > origin
                status_up += _ordered(state) > origin
                predictions = []
                for row in rows:
                    if p == "P1" and row["arm"] != "dose":
                        continue
                    if row["arm"] not in {"repair_response", "repair_state", "dose"}:
                        continue
                    if row["arm"] == "dose" and row.get("dose") not in (.05, .2, .5):
                        continue
                    expected, _ = _predict(mappings, row)
                    predictions.append({"arm": row["arm"], "dose": row.get("dose"),
                                        "expected_partition": expected, "observed_partition": _ordered(row),
                                        "original_partition": origin})
                    if expected is not None and _ordered(row) is not None and expected != origin:
                        candidates += 1
                        returns += _ordered(row) == expected
                full, values = arms.get("full", anchors.get(p)), [r.get("loss") for r in (orig, resp, state)]
                if full is not None and all(finite(v) for v in [*values, full.get("loss")]):
                    origin_loss, response_loss, state_loss = values
                    full_loss = full["loss"]
                    denom = origin_loss - full_loss
                    shares = {"response": (origin_loss - response_loss) / denom if denom > 1e-10 else None,
                              "state": (origin_loss - state_loss) / denom if denom > 1e-10 else None,
                              "interaction": response_loss + state_loss - origin_loss - full_loss}
                else:
                    shares = {"response": None, "state": None, "interaction": None}
                fractions.append(dict(platform=p, backbone=backbone, cluster_id=cluster,
                                      partitions={"natural": origin, "repair_response": _ordered(resp),
                                                  "repair_state": _ordered(state),
                                                  "full": _ordered(full) if full is not None else None},
                                      variant_predictions=predictions, **shares))
            n = len(eligible)
            valid = n == 8
            basis = dict(n=n, response_near=near, state_unchanged=same,
                         response_up=response_up, state_up=status_up)
            line = "main" if backbone == "DeepONet" else "FNO_repeat"
            if p == "P1":
                out.append(claim("C1.2", p, valid, near >= 7 and same >= 7, stats=basis,
                                 reason="需要八个完整2×2配对簇", line=line))
            for channel, moves in (("response", response_up), ("state", status_up)):
                if channel == "response" or p != "P1":
                    out.append(claim("C1.2", f"{p}/{backbone}", valid, moves >= 7,
                                     stats={"n": n, "upward_transitions": moves},
                                     line=f"{channel}_moves_partition",
                                     reason="需要八个完整配对簇"))
            if p != "P1" or backbone == "DeepONet":
                ok = valid and p in mappings and candidates >= 8
                out.append(claim("C1.2", p, ok, ok and returns / candidates >= .75,
                                 stats={**basis, "predicted_change": candidates, "observed_match": returns},
                                 reason="需C1.1通过、8个完整簇及至少8个预测会换分区的变体",
                                 line="joint_map_" + line if p != "P1" else "dose_P1"))
            if backbone == "DeepONet":
                comparisons = [(resp["e10"], state["e10"]) for orig, resp, state in eligible
                               if orig.get("sigma", 0) > 0 and finite(resp.get("e10")) and finite(state.get("e10"))]
                wins = sum(r - s >= 1e-10 for r, s in comparisons)
                if p == "P1":
                    out.append(claim("C2.1", p, valid and len(comparisons) == 8,
                                     near >= 7 and same >= 7 and wins >= 7,
                                     stats={"n": len(comparisons), "state_larger_e10_reduction": wins},
                                     reason="P1 双重分离需八个完整配对簇"))
                else:
                    out.append({"claim": "C2.1", "scope": p, "line": "description",
                                "status": "描述", "n": len(comparisons),
                                "state_larger_e10_reduction": wins})
    pool = [r for r in a if r["platform"] == "P1" and r["controller"] == "LR"]
    def gap(rows):
        x = stratified_auc(rows, "e10")["auc"]
        y = stratified_auc(rows, "e10", layer=())["auc"]
        return x - y if x is not None and y is not None else None
    observed = gap(pool)
    ci = percentile_ci(gap(draw) for draw in cluster_resamples(pool, replicates=replicates)) if observed is not None else (None, None)
    out.append(claim("C2.1", "P1", ci[0] is not None, ci[0] is not None and ci[0] > 0,
                     line="stratified_minus_unstratified_e10", stats={"gap": observed, "low": ci[0], "high": ci[1]}))
    for (platform, method), group in _keyed(
        [r for r in a if r["controller"] in ("LR", "DPC")], "platform", "controller"
    ).items():
        for reading in ("e1", "e10"):
            out.append({"claim": "C2.1", "scope": platform, "line": "open_loop_auc",
                        "status": "描述", "method": method, "reading": reading,
                        "stratified": stratified_auc(group, reading),
                        "unstratified": stratified_auc(group, reading, layer=())})
    for key, group in _keyed(fractions, "platform", "backbone").items():
        for channel in ("response", "state"):
            ci = order_interval([r[channel] for r in group])
            out.append({"claim": "C1.2", "scope": "/".join(key), "line": channel + "_share",
                        "status": "描述", "n": len(group), "low": ci[0], "high": ci[1]})
    return out, fractions


def mpc_interventions(rows):
    """Describe the independently fitted FNO MPC endpoints on the 2×2 intervention."""
    rows = [r for r in rows if r["controller"] == "MPC" and r["backbone"] in ("FNO", "truth")]
    out = []
    for (p,), pool in _keyed(rows, "platform").items():
        arms = ("natural", "repair_response", "repair_state", "full")
        counts = {arm: dict.fromkeys(CLASSES, 0) for arm in arms}
        anchors = [r for r in pool if r["backbone"] == "truth" and r["arm"] == "full"]
        paired = 0
        for group in _keyed([r for r in pool if r["backbone"] == "FNO"], "cluster_id").values():
            endpoints = {r["arm"]: r.get("ruler_b") for r in group if r["arm"] in arms}
            if "full" not in endpoints and len(anchors) == 1:
                endpoints["full"] = anchors[0].get("ruler_b")
            if all(endpoints.get(arm) in CLASSES for arm in arms):
                paired += 1
            for arm, tier in endpoints.items():
                if tier in CLASSES:
                    counts[arm][tier] += 1
        out.append({"claim": "C1.2", "scope": f"{p}/FNO", "line": "MPC_partitions",
                    "status": "描述", "n": paired, "partition_counts": counts})
    return out


def _range(rows, platforms, method):
    return [r for r in rows if r["platform"] in platforms and r["controller"] == method]


def _lease_omits_unet_ensemble(rows):
    return any(row["backbone"] == "U-Net" and row.get("ensemble_omitted_by_lease") in (True, "True", "true")
               for row in rows)


def _sum_harm(rows):
    return sum(any(r.get("harmful") is True for r in group)
               for group in _keyed(rows, "cluster_id").values())


def transfer_test(rows, platforms, threshold):
    pool = _range(rows, platforms, "LR")
    observed = [r for r in pool if r.get("harmful") is not None]
    positive = [r for r in observed if r["sigma"] > 0]
    deployable = [r for r in positive if r.get("design_failed") is not True]
    could_harm = _sum_harm(deployable)
    eligible = [r for r in deployable if r["harmful"] is False]

    def released(r):
        return recorded_release(r, "D0_LR_release", r.get("D0_status") == "complete"
                                and finite(r.get("D0")) and r["D0"] < threshold)

    n = len(_keyed(observed, "cluster_id"))
    harms = _sum_harm([r for r in observed if released(r)])
    upper = precision_upper(harms, n)
    admissible = precision_upper(0, n)
    release = sum(released(r) for r in eligible) / len(eligible) if eligible else None
    valid = could_harm >= 10 and admissible is not None and admissible <= .05 and release is not None
    if could_harm < 10:
        reason = "σ>0 时总是 LR 会有害的簇不足10"
    elif admissible is None or admissible > .05:
        reason = "数据簇数不足以达到预定安全上界"
    else:
        reason = "缺少完整结局或可放行的安全组"
    new = _range(pool, ("P3", "P4"), "LR")
    new_n = len(_keyed(new, "cluster_id"))
    new_harm = _sum_harm([r for r in new if released(r)])
    new_possible = _sum_harm([r for r in new if r["sigma"] > 0])
    return claim("C2.3", "+".join(platforms), valid, valid and upper <= .05 and release >= .5,
                 reason=reason, stats=dict(n=n, harm_possible=could_harm, released_harm=harms, upper_95=upper,
                                            design_failures=sum(r.get("design_failed") is True for r in pool),
                                            release_safe=release, safe_models=len(eligible),
                                            positive_sigma_n=len(_keyed(positive, "cluster_id")),
                                            positive_sigma_upper_95=precision_upper(
                                                _sum_harm([r for r in positive if released(r)]),
                                                len(_keyed(positive, "cluster_id"))),
                                            p2_clusters=len(_keyed(_range(pool, ("P2",), "LR"), "cluster_id")),
                                            p2_harm=_sum_harm([r for r in pool if r["platform"] == "P2" and released(r)]),
                                            new_platform_clusters=new_n, new_platform_harm=new_harm,
                                            new_platform_harm_possible=new_possible,
                                            new_platform_upper_95=precision_upper(new_harm, new_n)))


def ordered_transfer(rows, retained, threshold):
    nonlinear = [p for p in retained if p != "P1"]
    new = [p for p in nonlinear if p != "P2"]
    tested = []
    if len(new) >= 2:
        tested.append(transfer_test(rows, new, threshold))
        if tested[-1]["status"] in (PASS, UNKNOWN) and nonlinear != new:
            tested.append(transfer_test(rows, nonlinear, threshold))
    else:
        tested.append(transfer_test(rows, nonlinear, threshold))
    if "P1" in retained:
        tested.append({**transfer_test(rows, ["P1"], threshold), "line": "P1_repeat"})
    lr = [r for r in rows if r["controller"] == "LR"]
    for (platform,), pool in _keyed(lr, "platform").items():
        method_harm = _method_harm_clusters(pool)
        if method_harm:
            tested.append({**transfer_test([r for r in pool if r["cluster_id"] not in method_harm],
                                            [platform], threshold),
                           "line": "excluding_method_harm", "excluded_clusters": len(method_harm)})
        safe = [not r["harmful"] for r in pool if r.get("harmful") is not None]
        score = [r["D0"] if r.get("D0_status") == "complete" and finite(r.get("D0")) else np.inf
                 for r in pool if r.get("harmful") is not None]
        frozen = balanced_accuracy(safe, [x < threshold for x in score])
        choices = sorted({float(np.nextafter(x, np.inf)) for x in score if math.isfinite(x)})
        available = [balanced_accuracy(safe, [x < cut for x in score]) for cut in [-np.inf, *choices]]
        best = max((value for value in available if value is not None), default=None)
        tested.append({"claim": "C2.3", "scope": platform, "line": "retrospective_transfer_cost",
                       "status": "描述", "n": len(score), "frozen_ba": frozen, "retrospective_ba": best,
                       "transfer_cost_ba": best - frozen if best is not None and frozen is not None else None})
    for (architecture,), group in _keyed(lr, "backbone").items():
        if architecture in ("FNO", "U-Net") and nonlinear:
            tested.append({**transfer_test(group, nonlinear, threshold),
                           "line": "backbone_transfer", "backbone": architecture})
    return tested


def _method_harm_clusters(rows):
    return {r["cluster_id"] for r in rows if r.get("method_harm") is True}


def comparator_test(pool, scope, method, measure, *, replicates, required):
    pool = [r for r in pool if r.get("design_failed") is not True]
    outcomes = stratified_auc(pool, measure)
    positive = stratified_auc([r for r in pool if r.get("sigma", 0) > 0], measure)
    harmful = sum(r.get("harmful") is True for r in pool)
    shortfall = []
    if harmful < 10:
        shortfall.append(f"有害例 {harmful}/10")
    if positive["mixed_layers"] < 6:
        shortfall.append(f"非零激励混合层 {positive['mixed_layers']}/6")

    def matched(rows, field):
        subset = [r for r in rows if r.get(measure) is not None and r.get(field) is not None]
        return stratified_auc(subset, measure), stratified_auc(subset, field)

    pairs = {field: matched(pool, field) for field in required}
    missing = [field for field, (main, baseline) in pairs.items() if
               main["auc"] is None or baseline["auc"] is None]
    if missing:
        shortfall.append("有效成对 AUC 不足 " + "、".join(missing))
    if shortfall:
        return claim("C2.2", scope, False, False,
                     stats=dict(method=method, main_reading=measure, harmful=harmful, **outcomes,
                                positive_sigma_mixed_layers=positive["mixed_layers"],
                                comparator_results={field: {"mechanism": pair[0], "baseline": pair[1]}
                                                    for field, pair in pairs.items()}),
                     reason="。".join(shortfall))
    gaps = {name: [] for name in required}
    for sample in cluster_resamples(pool, replicates=replicates):
        for name in required:
            main, baseline = matched(sample, name)
            if main["auc"] is not None and baseline["auc"] is not None:
                gaps[name].append(main["auc"] - baseline["auc"])
    result = {}
    for name, (main, baseline) in pairs.items():
        low, high = percentile_ci(gaps[name])
        point = main["auc"] - baseline["auc"]
        result[name] = {"mechanism": main, "baseline": baseline, "gap": point,
                        "low": low, "high": high, "draws": len(gaps[name]),
                        "passed": low is not None and point >= .05 and low > 0}
    valid = all(r["low"] is not None for r in result.values())
    return claim("C2.2", scope, valid, all(r["passed"] for r in result.values()),
                 stats=dict(method=method, main_reading=measure, harmful=harmful, **outcomes,
                            positive_sigma_mixed_layers=positive["mixed_layers"], comparator_results=result))


def compare_readings(rows, retained, *, replicates):
    lease_cut = _lease_omits_unet_ensemble(rows)
    if lease_cut:
        rows = [row for row in rows if row["backbone"] in BACKBONES[:2]]
    nonlinear = [p for p in retained if p != "P1"]
    new = [p for p in nonlinear if p != "P2"]
    out = []

    def test(scopes, method, measure, fields):
        out.append(comparator_test(_range(rows, scopes, method), "+".join(scopes),
                                   method, measure, replicates=replicates, required=fields))
        return out[-1]["status"]

    first = new if len(new) == 2 else nonlinear
    methods = {row["controller"] for row in rows}
    for method in (m for m in ("LR", "DPC", "MPC") if m in methods):
        fields = PRACTICAL if method != "MPC" else MPC_PRACTICAL
        if method == "LR":
            prior = test(first, method, "D0_risk", fields)
            if first != nonlinear and prior in (PASS, UNKNOWN):
                test(nonlinear, method, "D0_risk", fields)
        else:
            test(nonlinear, method, "D0_risk", fields)
            if new:
                test(new, method, "composite_risk", fields)
        if "P1" in retained:
            results = comparator_test(_range(rows, ("P1",), method), "P1", method, "D0_risk",
                                      replicates=replicates, required=tuple(f for f in fields if f != "nn_fqe"))
            out.append({**results, "line": "P1_repeat"})
        line = "MPC_FNO" if method == "MPC" else "reading_description"
        for platform in retained:
            subset = _range(rows, (platform,), method)
            if not subset:
                continue
            positive = [r for r in subset if r.get("sigma", 0) > 0]
            invalid = {}
            for (tier,), group in _keyed(subset, "tier").items():
                known = [r for r in group if r.get("D0_status") is not None]
                invalid[tier] = {"n": len(known), "invalid": sum(r["D0_status"] != "complete"
                                                                for r in known)}
            out.append({"claim": "C2.2", "scope": platform, "line": line,
                        "status": "描述", "method": method, "n": len(subset),
                        "d0_undefined_by_tier": invalid,
                        "stratified": {key: stratified_auc(subset, key)
                                       for key in ("D0_risk", "L_cons", "composite_risk", *fields)},
                        "positive_sigma": {key: stratified_auc(positive, key)
                                           for key in ("D0_risk", "L_cons", "composite_risk", *fields)},
                        "cross_backbone_d0": _discordant_order(subset, "D0_risk", "harmful")})
    for scope in out.copy():
        if scope.get("method") != "LR" or scope["line"] not in {"main", "P1_repeat"}:
            continue
        group = _range(rows, scope["scope"].split("+"), "LR")
        excluded = _method_harm_clusters(group)
        p2 = _range(group, ("P2",), "LR")
        scope["p2_rows"] = len(p2)
        scope["p2_harmful"] = sum(r.get("harmful") is True for r in p2)
        if excluded:
            report = comparator_test([r for r in group if r["cluster_id"] not in excluded],
                                     scope["scope"], "LR", scope["main_reading"], replicates=replicates,
                                     required=tuple(scope["comparator_results"]))
            out.append({**report, "line": "excluding_method_harm", "excluded_clusters": len(excluded)})
    scopes = {"backbone_scope": BACKBONES[:2]} if lease_cut else {}
    return [{**r, **scopes, "line": "MPC_FNO" if r.get("method") == "MPC" and
             r["line"] == "main" else r["line"]} for r in out]


def mitigation(rows, gate, retained, *, threshold, practical_thresholds, replicates, repeat=False, main_reading=None):
    line = "P1_repeat" if repeat else "main"
    lease_cut = _lease_omits_unet_ensemble(rows)
    layer3_scope = {"layer3_backbones": BACKBONES[:2]} if lease_cut else {}
    main = [r for r in gate if r["line"] == line]
    if not main:
        return [claim("C3.1", "+".join(retained), False, False, line=line,
                      stats={"n": 0, "best_comparator": None, **layer3_scope}, reason="缺少对应范围的迁移判定")]
    extended = [r for r in main if r["status"] == PASS]
    overall = extended[-1] if extended else main[-1]
    platforms = (overall["scope"].split("+") if extended or repeat else
                 [p for p in retained if p in ("P3", "P4")])
    methods = _keyed([r for r in rows if r["platform"] in platforms], "unit_id")
    pool, all_lr = [], _range(rows, platforms, "LR")
    if repeat:
        best = main_reading if main_reading in MITIGATION_PRACTICAL else None
    else:
        comparator_lr = [r for r in all_lr if r["backbone"] in BACKBONES[:2]] if lease_cut else all_lr
        ranked = [(stratified_auc(comparator_lr, name)["auc"], name)
                  for name in MITIGATION_PRACTICAL if name in practical_thresholds]
        best = max(((auc, name) for auc, name in ranked if auc is not None), default=(None, None))[1]
    for group in methods.values():
        controllers = {r["controller"]: r for r in group}
        if not {"LR", "DPC"}.issubset(controllers):
            continue
        lr, dpc = controllers["LR"], controllers["DPC"]
        if not finite(lr.get("loss_public")) or not finite(dpc.get("loss_public")):
            continue
        pess = controllers.get("PESS", {})
        gated = recorded_release(lr, "D0_LR_release", lr.get("D0_status") == "complete"
                                 and finite(lr.get("D0")) and lr["D0"] < threshold)
        cutoff = practical_thresholds.get(best)
        practical = best is not None and recorded_release(
            lr, "practical_LR_release", finite(cutoff) and finite(lr.get(best)) and lr[best] < cutoff, reading=best)
        pool.append({**lr, "rule": lr["loss_public"] if gated else 1.0, "rule_harm": gated and lr["harmful"],
                     "best_practical": (lr["loss_public"] if practical else 1.0) if best is not None else None,
                     "best_practical_harm": practical and lr["harmful"],
                     "always_LR": lr["loss_public"], "always_DPC": dpc["loss_public"], "always_old": 1.0,
                     "pess": pess.get("loss_public"), "pess_harm": pess.get("harmful")})
    if not pool:
        return [claim("C3.1", "+".join(platforms), False, False, line=line,
                      stats={"n": len(pool), "best_comparator": best, **layer3_scope},
                      reason="缺少同尺度 LR/DPC 与门控结果")]
    fixed = ("always_LR", "always_DPC", "always_old")
    def mean_gap(group, key):
        return float(np.mean([r["rule"] - r[key] for r in group]))
    draws = list(cluster_resamples(pool, replicates=replicates))
    summary = {key: (mean_gap(pool, key), percentile_ci(mean_gap(draw, key) for draw in draws))
               for key in fixed}
    second = all(stat[1][1] is not None and stat[1][1] < 0 for stat in summary.values())
    comp = {}
    comparator_pool = [r for r in pool if r["backbone"] in BACKBONES[:2]] if lease_cut else pool
    for key in ("pess", "best_practical"):
        subset = [r for r in comparator_pool if finite(r[key])]
        if not subset:
            comp[key] = {"covered": 0, "not_dominated": None}
            continue
        harmed = lambda field: sum(any(r[field] for r in group)
                                   for group in _keyed(subset, "cluster_id").values())
        delta = mean_gap(subset, key)
        ci = percentile_ci(mean_gap(draw, key) for draw in cluster_resamples(subset, replicates=replicates))
        comp[key] = {"covered": len(subset), "u_harm": harmed("rule_harm"),
                     "comparator_harm": harmed(key + "_harm"), "gap": delta, "low": ci[0], "high": ci[1],
                     "not_dominated": harmed(key + "_harm") > harmed("rule_harm") or delta <= 1e-10,
                     "lower_mean_loss_with_interval": ci[1] is not None and ci[1] < 0}
    third_valid = all(r["not_dominated"] is not None for r in comp.values())
    third = third_valid and all(r["not_dominated"] for r in comp.values())
    gain = sum(1 - min(r["always_LR"], 1) for r in pool)
    retained_gain = sum(1 - r["rule"] for r in pool) / gain if gain > 0 else None
    valid = overall["status"] != UNKNOWN and (overall["status"] == FAIL or third_valid)
    by_sigma = {}
    for cohort_name, cohort in (("zero", [r for r in pool if r["sigma"] == 0]),
                                ("positive", [r for r in pool if r["sigma"] > 0])):
        if cohort:
            groups = _keyed(cohort, "cluster_id")
            by_sigma[cohort_name] = {
                "models": len(cohort), "clusters": len(groups),
                "released_harmful_clusters": sum(any(r["rule_harm"] for r in group) for group in groups.values()),
                "mean_loss_public": {key: float(np.mean([r[key] for r in cohort]))
                                     for key in ("rule", *fixed)}}
    return [claim("C3.1", "+".join(platforms), valid, overall["status"] == PASS and second and third,
                  line=line, reason=overall.get("reason") if overall["status"] == UNKNOWN else
                  "悲观 DPC 或换读数的配对比较缺失",
                  stats=dict(n=len(pool), layer1=overall["status"], layer2=second, layer3=third if third_valid else None,
                             fixed=summary, second_comparators=comp, best_comparator=best,
                             p1_inherited_comparator=best if repeat else None,
                             lr_rows=len(all_lr),
                             retained_improvement=retained_gain, by_sigma=by_sigma, **layer3_scope))]


def pessimism_sensitivity(rows):
    methods = ("DPC", "PESS_LOW", "PESS", "PESS_HIGH")
    out = []
    for (platform,), pool in _keyed([r for r in rows if r["backbone"] == "DeepONet"], "platform").items():
        matched = []
        for group in _keyed(pool, "unit_id").values():
            endpoints = {r["controller"]: r for r in group if r["controller"] in methods}
            if all(method in endpoints and finite(endpoints[method].get("loss_public"))
                   and endpoints[method].get("harmful") is not None for method in methods):
                matched.append(endpoints)
        summary = {}
        for method in methods:
            subset = [r[method] for r in matched]
            summary[method] = {"harmful_clusters": _sum_harm(subset),
                               "mean_loss_public": float(np.mean([r["loss_public"] for r in subset]))
                               if subset else None}
        out.append({"claim": "C3.1", "scope": f"{platform}/DeepONet", "line": "pessimism_lambda_sensitivity",
                    "status": "描述" if matched else UNKNOWN,
                    "reason": None if matched else "缺少同数据的四个完整 λ 对照",
                    "n": len(matched), "endpoint_summary": summary})
    return out


def _dose_data(a, c, *, method="DPC"):
    # Primary dose end points at s=0 and s=1 reuse A at common sigma4.
    controls = [r for r in a if r["tier"] in ("LOG4", "EP4") and r["controller"] == method]
    endpoints = [{**row, "dose": 0. if row["tier"] == "LOG4" else 1.,
                  "arm": "dose", "cluster_id": f"{row['platform']}/dose/{row['seed_index']}"}
                 for row in controls]
    return [r for r in c if r["controller"] == method] + endpoints


def factors(a, c, mappings, retained):
    out, pairs, merges, consistency = [], [], [], []
    lr_dose = _dose_data(a, c, method="LR")
    c = _dose_data(a, c)
    for p in retained:
        main = [row for row in c if row["platform"] == p]
        for backbone in BACKBONES[:2]:
            condition = "main" if backbone == "DeepONet" else "FNO_repeat"
            pool = [row for row in main if row["backbone"] == backbone]
            grouped = _keyed(pool, "cluster_id")
            outcome_doses, mediator_doses = [], []
            components = defaultdict(list)
            for (cluster,), rows in grouped.items():
                units = {r["dose"]: r for r in rows if r["arm"] == "dose"}
                if set(units) == {0., .1, .3, 1.}:
                    for field, direction in (("c_score", 1), ("state_error", -1)):
                        members = [units[s].get(field) for s in (0., .1, .3, 1.)]
                        if all(finite(v) for v in members):
                            components[field].append([direction * v for v in members])
                    loss = [units[s].get("loss_public") for s in (0., .1, .3, 1.)]
                    mediator = ([units[s].get("c_score") for s in (0., .1, .3, 1.)] if p == "P1"
                                else [_predict(mappings, units[s])[1] for s in (0., .1, .3, 1.)])
                    if all(finite(v) for v in loss):
                        outcome_doses.append([-v for v in loss])
                    if all(finite(v) for v in mediator):
                        mediator_doses.append(mediator)
                budget = [r for r in rows if r["arm"] == "double_budget"]
                if len(budget) == 1 and .1 in units:
                    values = budget[0].get("loss_public"), units[.1].get("loss_public")
                    if all(finite(v) for v in values):
                        improvement = values[0] - values[1]
                        pairs.append({"platform": p, "cluster_id": cluster, "backbone": backbone,
                                      "double_budget_minus_tenth_dose": improvement})
                        if backbone == "DeepONet":
                            merges.append((p, improvement))

            def dose_claim(code, doses, line):
                valid = len(doses) == 8
                metrics = exact_page(doses) if valid else {"p": None, "n": len(doses)}
                out.append(claim(code, p, valid, valid and metrics["p"] < .05,
                                 line=line, stats={**metrics, "backbone": backbone,
                                                   "calibrated_endpoint": backbone == "DeepONet"},
                                 reason="需要8个完整配对剂量簇及有效中介读数"))
                return out[-1]["status"]

            end_status = dose_claim("C3.2", outcome_doses, "dose_" + condition)
            medium_status = dose_claim("C1.3", mediator_doses, "coverage_mediator_" + condition)
            both = {end_status, medium_status}
            out.append(claim("C1.3", p, UNKNOWN not in both, both == {PASS},
                             line="coverage_" + condition, stats={"mediator": medium_status, "endpoint": end_status}))
            out.append({"claim": "C1.3", "scope": p, "line": "coverage_components_" + condition,
                        "status": "描述", "backbone": backbone,
                        "dose_trend_by_reading": {field: exact_page(values) if len(values) == 8 else
                                                   {"n": len(values), "p": None}
                                                   for field, values in components.items()}})
            logs = [r for r in a if r["platform"] == p and r["backbone"] == backbone
                    and r["controller"] == "DPC" and r["tier"].startswith("LOG")]
            values = [(r["c_score"] if p == "P1" else _predict(mappings, r)[1], r["sigma"]) for r in logs]
            values = [(v, s) for v, s in values if finite(v)]
            valid = len(values) == 32 and len({s for _, s in values}) == 4
            status = sigma_trend(*map(list, zip(*values))) if valid else {"p": None, "n": len(values)}
            out.append(claim("C1.3", p, valid, valid and status["p"] < .05,
                             stats={**status, "calibrated_bands": True},
                             line="sigma_" + condition, reason="需要四档合计32簇及有效中介"))
            trends = {}
            for field, direction in (("c_score", 1), ("state_error", -1), ("loss", -1)):
                values = [(direction * r[field], r["sigma"]) for r in logs if finite(r.get(field))]
                trends[field] = (sigma_trend(*map(list, zip(*values))) if
                                 len(values) == 32 and len({s for _, s in values}) == 4 else
                                 {"n": len(values), "p": None})
            out.append({"claim": "C1.3", "scope": p, "line": "sigma_components_" + condition,
                        "status": "描述", "backbone": backbone, "calibrated_bands": True,
                        "sigma_trend_by_reading": trends})
            check = [r for r in lr_dose if r["platform"] == p and r["backbone"] == backbone
                     and r["arm"] in ("dose", "double_budget")]
            if check:
                out.append({"claim": "C3.2", "scope": p, "line": "LR_safety_" + condition,
                            "status": "描述", "backbone": backbone,
                            "by_arm_dose": [{"arm": arm, "dose": dose,
                                             "harmful": sum(r.get("harmful") is True for r in group),
                                             "observed": sum(r.get("harmful") is not None for r in group)}
                                            for (arm, dose), group in _keyed(check, "arm", "dose").items()]})
    counts = {p: sum(platform == p for platform, _ in merges) for p in retained}
    valid = bool(counts) and all(value == 8 for value in counts.values())
    pooled = exact_signed_sum([v for _, v in merges]) if valid else {"p": None, "n": len(merges)}
    out.append(claim("C3.2", "+".join(retained), valid, valid and pooled["p"] < .05,
                     line="pooled_budget", stats={**pooled, "n_by_platform": counts},
                     reason="每个保留平台需要八个完整配对簇"))
    pollution_platforms = ["P1"] + (["P3"] if "P3" in retained and "P3" in mappings else [])
    pollution = [r for r in c if r["platform"] in pollution_platforms and r["backbone"] == "FNO"
                 and r["arm"] in ("polluted", "filtered")]
    diff_medium, diff_outcome = defaultdict(list), defaultdict(list)
    for (platform, _), rows in _keyed(pollution, "platform", "cluster_id").items():
        group = {r["arm"]: r for r in rows}
        if set(group) != {"polluted", "filtered"}:
            continue
        before, after = group["polluted"], group["filtered"]
        med = ([_predict(mappings, r)[1] for r in (before, after)] if platform != "P1"
               else [r.get("c_score") for r in (before, after)])
        ends = [r.get("loss") for r in (before, after)]
        if all(finite(v) for v in med):
            diff_medium[platform].append(med[1] - med[0])
        if all(finite(v) for v in ends):
            diff_outcome[platform].append(ends[0] - ends[1])
    pm = exact_sign([v for values in diff_medium.values() for v in values])
    po = exact_sign([v for values in diff_outcome.values() for v in values])
    valid = min(pm["n"], po["n"]) >= 5
    out.append(claim("C1.3", "+".join(pollution_platforms), valid, valid and max(pm["p"], po["p"]) < .05,
                     line="pollution_main", stats={"mediator_sign": pm, "endpoint_sign": po},
                     reason="两项有效性至少各5个非并列污染配对"))
    for platform in pollution_platforms:
        out.append({"claim": "C1.3", "scope": f"{platform}/FNO", "line": "pollution_by_platform",
                    "status": "描述", "mediator_sign": exact_sign(diff_medium[platform]),
                    "endpoint_sign": exact_sign(diff_outcome[platform])})
    for row in c:
        if row.get("dose") in (0., 1.) or row.get("controller") != "DPC":
            continue
        pred, location = _predict(mappings, row)
        if pred is not None and _ordered(row) is not None:
            design = row["arm"], row.get("dose")
            consistency.append({**row, "actual_near": _ordered(row) == 2, "predicted_near": pred == 2,
                                "mediator_location": location, "design": design})
    y = [row["actual_near"] for row in consistency]
    b = [row["predicted_near"] for row in consistency]
    ba = balanced_accuracy(y, b)
    design_error = None
    try:
        with_design = _consistency_with_design(consistency)
    except OrdinalConvergenceError as error:
        with_design, design_error = None, str(error)
    out.append(claim("C1.3", "+".join(retained), ba is not None, ba is not None and ba >= .8,
                     line="consistency", stats={"balanced_accuracy": ba, "n": len(y),
                                                "ba_adding_design_cluster_holdout": with_design,
                                                "adding_design_unavailable_reason": design_error,
                                                "ba_gain_adding_design": with_design - ba if
                                                with_design is not None and ba is not None else None}))
    source = {"激励": "sigma_main", "覆盖": "coverage_main", "污染": "pollution_main"}
    factor_status = {}
    for factor, line in source.items():
        items = [r for r in out if r["claim"] == "C1.3" and r["line"] == line]
        statuses = [r["status"] for r in items]
        factor_status[factor] = {
            "status": UNKNOWN if not statuses or UNKNOWN in statuses else
                      PASS if all(status == PASS for status in statuses) else FAIL,
            "passed_scopes": [r["scope"] for r in items if r["status"] == PASS]}
    out.append({"claim": "C1.3", "scope": "+".join(retained), "line": "factor_summary",
                "status": "按因素报告", "passing_factors": sum(v["status"] == PASS
                                                           for v in factor_status.values()),
                "total_factors": len(source), "factor_status": factor_status})
    return out, pairs


def _consistency_with_design(rows):
    groups = _keyed(rows, "platform", "cluster_id")
    if len(groups) < 2:
        return None
    designs = sorted({row["design"] for row in rows}, key=str)[1:]

    def features(items):
        return [[row["mediator_location"], *(int(row["design"] == arm) for arm in designs)]
                for row in items]

    y, estimates = [], []
    for key, holdout in groups.items():
        train = [row for other, population in groups.items() if other != key for row in population]
        fit = ordinal_fit(features(train), [_ordered(row) for row in train])
        prediction, _ = ordinal_predict(fit, features(holdout))
        estimates.extend(prediction == 2)
        y.extend(row["actual_near"] for row in holdout)
    return balanced_accuracy(y, estimates)


def analyze(a, b, c, *, threshold, practical_thresholds, replicates=2000):
    for group in (a, b, c):
        normalize_design_outcomes(group)
    retained = [p for p in PLATFORMS if any(row["platform"] == p for row in a)]
    c1, mapping = c11(a, replicates=replicates)
    b_rows, fractions = c12_and_c21(a, b, mapping, replicates=replicates)
    gates = ordered_transfer(a, retained, threshold)
    a_rows = c1 + b_rows + compare_readings(a, retained, replicates=replicates) + gates
    main_mitigation = mitigation(a, gates, retained, threshold=threshold,
                                 practical_thresholds=practical_thresholds, replicates=replicates) if retained else []
    a_rows.extend(main_mitigation)
    if "P1" in retained:
        best = main_mitigation[0].get("best_comparator") if main_mitigation else None
        a_rows.extend(mitigation(a, gates, retained, threshold=threshold, repeat=True,
                                 practical_thresholds=practical_thresholds, replicates=replicates,
                                 main_reading=best))
    for platform in (p for p in retained if p != "P1"):
        pool = _eligible(_range(a, (platform,), "DPC"), ("c_score",))
        crossfit = _cross_validate(pool, ("c_score",), "cluster_id")
        normal = [r for r in crossfit.get("heldout", []) if r["predicted_near"]]
        n_harm = sum(r.get("harmful") is True for r in normal)
        a_rows.append({"claim": "C3.1", "scope": platform, "line": "harm_despite_normal_c",
                       "status": UNKNOWN if crossfit.get("fit_error") else "描述", "reason": crossfit.get("fit_error"),
                       "predicted_near_from_c": len(normal),
                       "harmful": n_harm, "rate": n_harm / len(normal) if normal else None})
    c_rows, budget = factors(a, c, mapping, retained)
    return a_rows + pessimism_sensitivity(a) + c_rows, {"mechanism_interventions": fractions, "budget_pairs": budget}


def analyze_mpc(a, b, *, replicates):
    normalize_design_outcomes(a)
    normalize_design_outcomes(b)
    retained = [p for p in PLATFORMS if any(row["platform"] == p for row in a)]
    rows, _ = c11(a, replicates=replicates, method="MPC")
    rows.extend(mpc_interventions(b))
    rows.extend(compare_readings(a, retained, replicates=replicates))
    return rows, {"mechanism_interventions": [], "budget_pairs": []}
