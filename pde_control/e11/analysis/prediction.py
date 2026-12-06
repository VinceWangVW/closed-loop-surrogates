"""Frozen-scope prediction and paired redesign summaries for E11."""

from collections import defaultdict
from math import inf
from statistics import mean, median

from pde_control.e10.analysis.claims import PRACTICAL, verdict
from pde_control.e10.analysis.statistics import (
    BOOTSTRAP_SEED, REPLICATES, TIE, balanced_accuracy, cluster_resamples, exact_sign,
    percentile_ci, precision_upper, stratified_auc,
)
from .matching import by, cases, comparator_scope, matched_rows, ratio
from .rules import usable

METHODS = ("LR", "DPC")


def prediction_table(rows, *, replicates=REPLICATES):
    records = []
    for key, pool in sorted(by(rows, ("platform",)).items()):
        method = [row for row in pool if row["controller"] == "DPC"]
        for band, subset in (("positive", [row for row in method if row["sigma"] > 0]), ("all", method)):
            observed = []
            for row in subset:
                if row["ruler_b"] is None:
                    continue
                kappa = row["kappa"]
                observed.append({**row, "near": row["ruler_b"] == "near_optimal",
                                 "predict": bool(row["eligible"] and usable(kappa) and kappa >= .31)})
            positives = sum(row["near"] for row in observed)
            negatives = len(observed) - positives
            def balanced(sample):
                return balanced_accuracy([r["near"] for r in sample], [r["predict"] for r in sample])
            estimate = balanced(observed)
            low, high = percentile_ci(balanced(draw) for draw in cluster_resamples(observed, replicates=replicates))
            valid = positives >= 10 and negatives >= 10 and len(subset) == len(observed)
            records.append({"platform": key[0], "sigma": band, "registered": len(subset),
                            "observed__truth": len(observed), "near_optimal__truth": positives, "non_near__truth": negatives,
                            "balanced_accuracy__truth": estimate, "low95__truth": low, "high95__truth": high,
                            "status__truth": verdict(valid, estimate is not None and estimate >= .8) if band == "positive"
                            else "描述"})
    return records


def equal_deployment_table(rows, *, ensemble_fno_only=False):
    """Main scope pooled across platforms; platform rows are separate displays."""
    output, decisions = [], []
    for method in METHODS:
        group = [r for r in rows if r["controller"] == method]
        if not group:
            continue
        pools = [("ALL", group), *((key[0], sample) for key, sample in sorted(by(group, ("platform",)).items()))]
        for scope, pool in pools:
            # The twelve main/additional comparisons and sensitivity branches
            # are kept even for sparse per-platform output.
            comparisons = [{"scope": scope, "method": method, **item}
                           for item in matched_rows(pool, ensemble_fno_only=ensemble_fno_only)]
            output.extend(comparisons)
            selected = cases(pool)
            n_harmful = sum(r["harmful"] is True for r in selected)
            safe = [r for r in selected if r["harmful"] is False]
            safe_release = ratio(sum(r["rho_release"] for r in safe), len(safe))
            tests = {row["reading"]: row for row in comparisons if row["variant"] == "main"}
            decision = (n_harmful >= 10 and all(r["harmful"] is not None for r in selected))
            passes = safe_release is not None and safe_release >= .5 and all(
                tests[field]["comparison_pass__truth"] for field in PRACTICAL)
            extras = [row["comparison_pass__truth"] for row in comparisons if row["variant"] == "additional"]
            decisions.append({"claim": "C2.2′a", "scope": scope, "method": method, "total_harmful__truth": n_harmful,
                              "rho_safe_release_fraction__truth": safe_release,
                              "required_comparisons_passing__truth": sum(r["comparison_pass__truth"] for r in tests.values()),
                              "both_additional_pass__truth": bool(decision and passes and all(extras)),
                              "status__truth": verdict(decision, passes) if scope == "ALL" else "描述"})
    return output, decisions


def paired_auc(pool, field, *, replicates, ensemble_fno_only=False):
    scope = comparator_scope(pool, field, ensemble_fno_only=ensemble_fno_only)

    def scores(sample):
        comparable = [row for row in sample if row.get(field) is not None and row["risk_rho"] is not None]
        return stratified_auc(comparable, "risk_rho"), stratified_auc(comparable, field)

    left, right = scores(scope)
    if left["n_pairs"] != right["n_pairs"]:
        raise ValueError("AUC sides differ in comparable pairs")
    def gap(a, b):
        return a["auc"] - b["auc"] if a["auc"] is not None and b["auc"] is not None else None
    difference = gap(left, right)
    draws = (gap(*scores(sample))
             for sample in cluster_resamples(scope, replicates=replicates)) if left["n_pairs"] else ()
    low, high = percentile_ci(draws)
    return {"reading": field, "platforms": sorted({r["platform"] for r in scope}),
            "pairs__truth": left["n_pairs"], "mixed_layers__truth": left["mixed_layers"],
            "rho_auc__truth": left["auc"], "practice_auc__truth": right["auc"],
            "auc_gap__truth": difference, "low95__truth": low, "high95__truth": high,
            "bootstrap_replicates": replicates, "bootstrap_seed": BOOTSTRAP_SEED}


def auc_tables(rows, *, replicates=REPLICATES, ensemble_fno_only=False):
    positive = [{**row,
                 "risk_rho": row["rho"] if row["eligible"] else inf,
                 "risk_kappa": (-row["kappa"] if usable(row["kappa"]) else None) if row["eligible"] else inf}
                for row in rows if row["sigma"] > 0 and row["design_failed"] is False]
    differences, readings = [], []
    for key, pool in sorted(by(positive, ("controller",)).items()):
        for field in PRACTICAL:
            differences.append({"method": key[0], **paired_auc(pool, field, replicates=replicates,
                                                              ensemble_fno_only=ensemble_fno_only)})
        for (platform,), sample in sorted(by(pool, ("platform",)).items()):
            for field in ("risk_rho", "risk_kappa"):
                record = stratified_auc(sample, field)
                readings.append({"method": key[0], "platform": platform, "reading": field,
                                 "auc__truth": record["auc"], "pairs__truth": record["n_pairs"],
                                 "mixed_layers__truth": record["mixed_layers"]})
    return differences, readings


def design_pairs(units, method):
    pairs = []
    for unit in units:
        if unit["sigma"] <= 0 or not unit["eligible"]:
            continue
        original, new = (unit["outcomes"].get(name) for name in (method, "corrected_" + method))
        if original is None or new is None:
            continue
        old_loss, new_loss = original["loss_public"], new["loss_public"]
        pairs.append({**{key: unit[key] for key in ("platform", "backbone", "tier", "cluster_id", "unit_id")},
                      "old_loss__truth": old_loss, "new_loss__truth": new_loss,
                      "gap__truth": old_loss - new_loss if usable(old_loss) and usable(new_loss) else None,
                      "old_harm__truth": original["harmful"], "new_harm__truth": new["harmful"],
                      "newly_harmful__truth": original["harmful"] is False and new["harmful"] is True})
    return pairs


def paired_redesign_table(units):
    summaries, details, cluster_average = [], [], []
    for method in METHODS:
        pairs = design_pairs(units, method)
        details.extend({"method": method, **row} for row in pairs)
        registered = [u for u in units if method in u["outcomes"]]
        cells = []
        for scope, fields in (("platform_backbone", ("platform", "backbone")), ("platform", ("platform",))):
            observed = by(pairs, fields)
            cells.extend((scope, key, observed.get(key, [])) for key in sorted(by(registered, fields)))
        cells.append(("pooled", ("ALL",), pairs))
        for scope, key, rows in cells:
            diffs = [r["gap__truth"] for r in rows if r["gap__truth"] is not None]
            sign = exact_sign(diffs)
            harmed = {r["cluster_id"] for r in rows if r["newly_harmful__truth"]}
            eligible_clusters = {r["cluster_id"] for r in rows}
            lower = sign["n"] >= 5 and len(diffs) == len(rows)
            status = verdict(lower, sign["p"] is not None and sign["p"] < .05)
            summaries.append({"method": method, "scope": scope, "platform": key[0],
                              "backbone": key[1] if len(key) == 2 else "ALL",
                              "paired_models": len(rows), "finite_pairs__truth": len(diffs),
                              "improved__truth": sign["positive"], "worsened__truth": sign["negative"],
                              "tied__truth": sign["ties"], "one_sided_sign_p__truth": sign["p"],
                              "status__truth": status if method == "DPC" and scope == "platform_backbone" else "描述",
                              "new_harm_models__truth": sum(r["newly_harmful__truth"] for r in rows),
                              "new_harm_clusters__truth": len(harmed), "eligible_clusters": len(eligible_clusters),
                              "new_harm_upper95__truth": precision_upper(len(harmed), len(eligible_clusters))})
        clusters = by([r for r in pairs if usable(r["gap__truth"])], ("platform", "tier", "cluster_id"))
        for (platform, tier, cluster), rows in sorted(clusters.items()):
            gap = mean(r["gap__truth"] for r in rows)
            cluster_average.append({"method": method, "platform": platform, "tier": tier, "cluster_id": cluster,
                                    "paired_backbones": len(rows), "mean_gap__truth": gap,
                                    "improved__truth": gap >= TIE, "worsened__truth": gap <= -TIE})
    return summaries, details, cluster_average


def estimates_and_abstention(units):
    rows = []
    scopes = (*sorted(by(units, ("platform", "tier")).items()),
              *sorted(by(units, ("platform", "tier", "backbone")).items()))
    for key, group in scopes:
        values = [unit["corrected_c"] for unit in group if usable(unit["corrected_c"])]
        inside = sum(.8 <= value <= 1.2 for value in values)
        n = len(group)
        rows.append({"platform": key[0], "tier": key[1], "backbone": key[2] if len(key) == 3 else "ALL",
                     "registered": n, "abstained": sum(not unit["eligible"] for unit in group),
                     "abstention_fraction": sum(not unit["eligible"] for unit in group) / n,
                     "known_corrected_c__truth": len(values), "median_corrected_c__truth": median(values) if values else None,
                     "within_0p8_to_1p2__truth": inside, "fraction_within_registered__truth": inside / n,
                     "estimated_accurately__truth": 4*inside >= 3*n})
    return rows
