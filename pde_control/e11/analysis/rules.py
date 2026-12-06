"""E11 deployment rules and their cluster-level endpoint summaries."""

from collections import defaultdict
from math import isfinite
from statistics import mean

from pde_control.e10.analysis.claims import MITIGATION_PRACTICAL, verdict
from pde_control.e10.analysis.statistics import (
    BOOTSTRAP_SEED, REPLICATES, cluster_resamples, percentile_ci, precision_upper, stratified_auc,
)
from .matching import ENSEMBLE_READINGS, by, comparator_scope, ratio

OLD = "old"
BASELINE = {"loss_public": 1., "harmful": False, "ruler_b": "old_policy_tie"}
PRIMARY = ("rho_LR", "debiased_LR")
SECONDARY = ("rho_DPC", "rho_best", "debiased_DPC", "debiased_best", "D0_LR", "unchecked_corrected_LR")
FIXED = ("always_LR", "always_DPC", "always_old")
METHODS = ("LR", "DPC", "corrected_LR", "corrected_DPC")
RULES = (*PRIMARY, *SECONDARY, *FIXED)


def usable(value):
    return value is not None and isfinite(value)


def valid(candidates, method):
    record = candidates.get(method)
    return bool(record is not None and record["design_attempted"] and record["design_failed"] is False)


def deploy(unit, methods, *, ignore_abstention=False):
    if not (unit["eligible"] or ignore_abstention):
        return OLD
    choices = [(unit["outcomes"][method]["rho"], method) for method in methods
               if valid(unit["outcomes"], method) and usable(unit["outcomes"][method]["rho"])]
    # Preserve the declared method order for an exactly tied rho.
    score, method = min(choices, key=lambda entry: entry[0], default=(1, OLD))
    return method if score < 1 else OLD


def derive_decisions(unit):
    outcomes = unit["outcomes"]
    preferred = "LR" if unit["has_lr"] else "DPC"
    corrected = "corrected_" + preferred
    legacy = outcomes.get("LR", {})
    return {
        "rho_LR": deploy(unit, (preferred,)),
        "debiased_LR": deploy(unit, (corrected,)),
        "rho_DPC": deploy(unit, ("DPC",)),
        "rho_best": deploy(unit, ("LR", "DPC")),
        "debiased_DPC": deploy(unit, ("corrected_DPC",)),
        "debiased_best": deploy(unit, ("corrected_LR", "corrected_DPC")),
        "D0_LR": "LR" if valid(outcomes, "LR") and legacy.get("D0_LR_release") is True else OLD,
        "unchecked_corrected_LR": "corrected_LR" if valid(outcomes, "corrected_LR") else OLD,
        "always_LR": "LR" if valid(outcomes, "LR") else OLD,
        "always_DPC": "DPC" if valid(outcomes, "DPC") else OLD,
        "always_old": OLD,
    }


def endpoint(unit, tag):
    return BASELINE if tag == OLD else unit["outcomes"][tag]


def cluster_ids(units):
    return {unit["cluster_id"] for unit in units}


def risk_limits(k, n):
    if not n:
        return None, None
    # Zero-sigma harms count against the positive-sigma denominator.
    upper = precision_upper(min(k, n), n)
    allowed = -1
    for candidate in range(n + 1):
        if precision_upper(candidate, n) <= .05:
            allowed = candidate
        else:
            break
    return upper, allowed


def summarize(units, rule):
    outcomes = [(unit, unit["decisions"][rule], endpoint(unit, unit["decisions"][rule])) for unit in units]
    positive = [(unit, tag, row) for unit, tag, row in outcomes if unit["sigma"] > 0]
    harms = cluster_ids(unit for unit, tag, row in outcomes if row["harmful"] is True)
    zero_harms = cluster_ids(unit for unit, tag, row in outcomes if unit["sigma"] == 0 and row["harmful"] is True)
    n = len(cluster_ids(unit for unit, _, _ in positive))
    upper, allowed = risk_limits(len(harms), n)
    safe = [(unit, tag) for unit, tag, row in positive
            if valid(unit["outcomes"], "LR" if unit["has_lr"] else "DPC")
            and unit["outcomes"]["LR" if unit["has_lr"] else "DPC"]["harmful"] is False]
    possible = cluster_ids(unit for unit, _, _ in positive
                           if unit["outcomes"]["LR" if unit["has_lr"] else "DPC"]["harmful"] is True)
    release_rate = ratio(sum(tag != OLD for unit, tag in safe), len(safe))
    deployment_rate = ratio(sum(tag != OLD for unit, tag, row in positive), len(positive))
    loss = [row["loss_public"] for _, _, row in outcomes]
    known = [value for value in loss if usable(value)]
    return {
        "rule": rule, "model_count": len(outcomes), "positive_sigma_models": len(positive),
        "clusters": len(cluster_ids(units)), "positive_sigma_clusters": n,
        "deployment_count": sum(tag != OLD for _, tag, _ in outcomes),
        "positive_sigma_deployment_fraction": deployment_rate,
        "harmful_clusters__truth": len(harms), "zero_sigma_harmful_clusters__truth": len(zero_harms),
        "harmful_cluster_ids__truth": sorted(harms), "allowed_harmful_clusters": allowed,
        "upper95_positive_sigma_denominator__truth": upper,
        "upper95_all_clusters__truth": risk_limits(len(harms), len(cluster_ids(units)))[0],
        "positive_sigma_safe_available__truth": len(safe),
        "positive_sigma_safe_released__truth": sum(tag != OLD for unit, tag in safe),
        "positive_sigma_safe_release_fraction__truth": release_rate,
        "positive_sigma_potential_harmful_clusters__truth": len(possible),
        "n_finite_loss__truth": len(known), "mean_loss_public__truth": mean(known) if known else None,
        "fraction_of_improvement_to_reference__truth": 1 - mean(known) if known else None,
        "unknown_harm_outcomes__truth": sum(row["harmful"] is None for _, _, row in outcomes),
    }


def mitigation_intervals(units, *, replicates=REPLICATES):
    for band, sample in (("all", units), ("positive", [u for u in units if u["sigma"] > 0])):
        comparisons = FIXED if any(unit["has_lr"] for unit in units) else tuple(
            name for name in FIXED if name != "always_LR")
        for comparison in comparisons:
            # LR comparisons apply only where the registered LR route exists.
            compared = [u for u in sample if comparison != "always_LR" or u["has_lr"]]
            rows = []
            for unit in compared:
                proposed = endpoint(unit, unit["decisions"]["debiased_LR"])["loss_public"]
                fixed = endpoint(unit, unit["decisions"][comparison])["loss_public"]
                if usable(proposed) and usable(fixed):
                    rows.append({**unit, "gap": proposed - fixed})
            values = [mean(r["gap"] for r in draw) for draw in cluster_resamples(rows, replicates=replicates)] if rows else []
            low, high = percentile_ci(values)
            yield {"sigma": band, "comparator": comparison,
                   "comparison_platforms": sorted({unit["platform"] for unit in compared}),
                   "registered_models": len(compared), "paired_models__truth": len(rows),
                   "mean_difference__truth": mean(row["gap"] for row in rows) if rows else None,
                   "low95__truth": low, "high95__truth": high,
                   "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": replicates if rows else 0,
                   "pass__truth": bool(rows and len(rows) == len(compared) and high is not None and high < 0)}


def safety_claim(summaries, intervals):
    rho, corrected = (summaries[name] for name in PRIMARY)
    identifiable = rho["positive_sigma_potential_harmful_clusters__truth"] >= 10 and not rho["unknown_harm_outcomes__truth"]
    risk = rho["upper95_positive_sigma_denominator__truth"]
    release = rho["positive_sigma_safe_release_fraction__truth"]
    rho_pass = risk is not None and risk <= .05 and release is not None and release >= .5
    corrected_risk = corrected["upper95_positive_sigma_denominator__truth"]
    deployed = corrected["positive_sigma_deployment_fraction"]
    corrected_safe = corrected_risk is not None and corrected_risk <= .05 and deployed is not None and deployed >= .5
    required = 2 * (3 if any(row["comparator"] == "always_LR" for row in intervals) else 2)
    finite = (not corrected["unknown_harm_outcomes__truth"] and len(intervals) == required
              and all(r["registered_models"] and r["registered_models"] == r["paired_models__truth"] for r in intervals))
    return {
        "C2.3′": verdict(identifiable, rho_pass),
        "C3.1′": verdict(finite, corrected_safe and all(r["pass__truth"] for r in intervals)),
        "C3.1′_safety_pass__truth": corrected_safe,
    }


def choose_practice_rule(units, *, ensemble_fno_only=False):
    """Descriptive E10-style strongest AUC and deploy-at-most-N finite cutoff."""
    positive = [u for u in units if u["sigma"] > 0]
    target = sum(unit["decisions"]["debiased_LR"] != OLD for unit in positive)
    eligible = []
    for unit in positive:
        method = "LR" if unit["has_lr"] else "DPC"
        if valid(unit["outcomes"], method):
            eligible.append(unit["outcomes"][method])
    scores = [(field, stratified_auc(comparator_scope(eligible, field, ensemble_fno_only=ensemble_fno_only),
                                     field)["auc"]) for field in MITIGATION_PRACTICAL]
    best, auc = max(((key, value) for key, value in scores if value is not None),
                    key=lambda item: item[1], default=(None, None))
    cutoff = None
    if best:
        applicable = comparator_scope(eligible, best, ensemble_fno_only=ensemble_fno_only)
        if ensemble_fno_only and best in ENSEMBLE_READINGS:
            target = sum(unit["decisions"]["debiased_LR"] != OLD for unit in positive if unit["backbone"].lower() == "fno")
        distribution = sorted(r[best] for r in applicable if usable(r.get(best)))
        for score in sorted(set(distribution)):
            if sum(point <= score for point in distribution) <= target:
                cutoff = score
            else:
                break
    extra = {"comparison": "practical_protection", "reading": best, "auc__truth": auc,
             "matched_target_models": target, "threshold": cutoff}
    for unit in units:
        method = "LR" if unit["has_lr"] else "DPC"
        row = unit["outcomes"][method]
        unit["decisions"]["practical_protection"] = (
            method if best and cutoff is not None and valid(unit["outcomes"], method)
            and usable(row.get(best)) and row[best] <= cutoff else OLD)
    return extra


def policy_outputs(units, *, ensemble_fno_only=False):
    """Preserve all rules and C3.1's matched descriptive comparator."""
    for unit in units:
        computed = derive_decisions(unit)
        for name, prior in unit.get("recorded_decisions", {}).items():
            if name in computed and prior != computed[name]:
                raise ValueError(f"Rule differs from its sealed decision: {unit['unit_id']}/{name}")
        unit["decisions"] = computed
    comparison = choose_practice_rule(units, ensemble_fno_only=ensemble_fno_only)
    scopes = [("ALL", units), *((key[0], group) for key, group in sorted(by(units, ("platform",)).items()))]
    rows = []
    for name, pool in scopes:
        for rule in (*RULES, "practical_protection"):
            applicable = pool
            if rule in {"D0_LR", "unchecked_corrected_LR", "always_LR"}:
                applicable = [unit for unit in pool if unit["has_lr"]]
            if rule == "practical_protection" and ensemble_fno_only and comparison["reading"] in ENSEMBLE_READINGS:
                applicable = [unit for unit in pool if unit["backbone"].lower() == "fno"]
            for band, sample in (("all", applicable), ("positive", [u for u in applicable if u["sigma"] > 0]),
                                 ("zero", [u for u in applicable if u["sigma"] == 0])):
                if sample:
                    rows.append({"scope": name, "sigma": band, **summarize(sample, rule)})
    intervals = list(mitigation_intervals(units))
    summaries = {row["rule"]: row for row in rows if row["scope"] == "ALL" and row["sigma"] == "all"}
    return rows, intervals, comparison, safety_claim(summaries, intervals)
