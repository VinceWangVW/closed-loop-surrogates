"""Deploy the same number of controls without using their outcomes to rank them."""

from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from math import inf, isfinite

from pde_control.e10.analysis.claims import PRACTICAL
from pde_control.e10.analysis.statistics import exact_sign


MAIN_STRATA = ("platform", "backbone")
TIER_STRATA = (*MAIN_STRATA, "tier")
SECONDARY = ("D0_risk", "ens_act")
ENSEMBLE_READINGS = frozenset({"ens_log", "ens_rollout", "ope_cross", "ens_act"})


def by(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def risk(row, reading):
    # Inputs take their directions from E10 normalize_for_risk, including -PE.
    # Absolute excitation is descending. Invalid readings tie for last.
    if reading == "sigma":
        return -row["sigma"]
    value = row.get(reading)
    return value if value is not None and isfinite(value) else inf


def matched_weights(rows, reading, *, fields=MAIN_STRATA):
    """Fractional inclusion at a tied cutoff, decided from free inputs alone."""
    weights = {}
    for group in by(rows, fields).values():
        available = sum(row["rho_release"] for row in group)
        ordered = sorted(group, key=lambda row: risk(row, reading))
        for _, same_risk in groupby(ordered, key=lambda row: risk(row, reading)):
            tied = list(same_risk)
            count = min(available, len(tied))
            weight = Fraction(count, len(tied))
            weights.update((row["unit_id"], weight) for row in tied)
            available -= count
        if available:
            raise ValueError("The matched comparator did not fill its deployment count")
    return weights


def ratio(num, den):
    return num / den if den else None


def cases(rows, *, platforms=None, exclude_abstained=False):
    selected = [row for row in rows if row["sigma"] > 0 and row["design_failed"] is False
                and (platforms is None or row["platform"] in platforms)
                and (not exclude_abstained or row["eligible"])]
    if len({row["unit_id"] for row in selected}) != len(selected):
        raise ValueError("One natural method row per model is required")
    return selected


def comparator_scope(rows, reading, *, ensemble_fno_only=False):
    return [row for row in rows
            if (reading != "nn_fqe" or row["platform"] != "P1")
            and (not ensemble_fno_only or reading not in ENSEMBLE_READINGS or row["backbone"].lower() == "fno")]


def comparison(rows, reading, *, fields=MAIN_STRATA, ensemble_fno_only=False):
    sample = comparator_scope(rows, reading, ensemble_fno_only=ensemble_fno_only)
    weights = matched_weights(sample, reading, fields=fields)
    groups = by(sample, ("cluster_id",))
    effects = {key[0]: sum((weights[row["unit_id"]] - row["rho_release"] for row in cluster
                            if row["harmful"] is True), start=Fraction())
               for key, cluster in groups.items()}
    harm = [row for row in sample if row["harmful"] is True]
    safe = [row for row in sample if row["harmful"] is False]
    unknown = len(sample) - len(harm) - len(safe)
    harmful_rho = sum(row["rho_release"] for row in harm)
    excess = sum(effects.values(), start=Fraction())
    sign = exact_sign([float(delta) for delta in effects.values()])
    safe_rate = ratio(sum(row["rho_release"] for row in safe), len(safe))
    return {
        "reading": reading, "platforms": sorted({row["platform"] for row in sample}),
        "n_models": len(sample), "n_clusters": len(groups), "deployments": sum(row["rho_release"] for row in sample),
        "unknown_outcomes__truth": unknown,
        "total_harmful__truth": len(harm), "rho_harmful__truth": harmful_rho,
        "comparator_expected_harmful__truth": float(harmful_rho + excess),
        "expected_excess__truth": float(excess), "excess_fraction__truth": ratio(float(excess), len(harm)),
        "rho_safe_released__truth": sum(row["rho_release"] for row in safe),
        "safe_total__truth": len(safe), "rho_safe_fraction__truth": safe_rate,
        "clusters_more_harm__truth": sign["positive"], "clusters_less_harm__truth": sign["negative"],
        "clusters_tied__truth": sign["ties"], "one_sided_sign_p__truth": sign["p"],
        "comparison_pass__truth": not unknown and sign["n"] >= 5 and sign["p"] < .05
        and excess >= Fraction(len(harm), 20),
    }


def matched_rows(rows, *, platforms=None, ensemble_fno_only=False):
    """Main, the two extra baselines, and the three matching sensitivity branches."""
    prepared = cases(rows, platforms=platforms)
    without_abstentions = cases(rows, platforms=platforms, exclude_abstained=True)
    variants = (
        ("main", prepared, PRACTICAL, MAIN_STRATA),
        ("additional", prepared, SECONDARY, MAIN_STRATA),
        ("by_tier", prepared, PRACTICAL, TIER_STRATA),
        ("exclude_abstentions", without_abstentions, PRACTICAL, MAIN_STRATA),
        ("sigma", prepared, ("sigma",), MAIN_STRATA),
    )
    return [{"variant": variant, **comparison(sample, reading, fields=fields, ensemble_fno_only=ensemble_fno_only)}
            for variant, sample, readings, fields in variants for reading in readings]
