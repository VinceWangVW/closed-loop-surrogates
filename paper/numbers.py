"""Compute manuscript numbers from archived experimental and theoretical tables."""

from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
import json
from math import isfinite, pi
from pathlib import Path
from statistics import mean, median

from .practice import practice_reading
from .sources import (
    FIGURES, PLATFORMS, STATUS, main_gate_rows, mitigation_verdict, one, optional_number, records, source_csv, source_json, theory_score, theory_source, truth, w2_predictions,
)


ALTERNATE_NEAR_OPTIMAL_LOSS = 0.1


def numbers():
    result = {}

    def record(key, value, source):
        if key in result:
            raise ValueError(f"Duplicate manuscript number: {key}")
        result[key] = {"value": value, "source": source}

    def fields(key, row, names, source, cast=float):
        for col, suffix in names.items():
            record(f"{key}.{suffix}", optional_number(row[col], cast), source)

    from pde_control.e10.analysis.claims import PRACTICAL
    from pde_control.e10.analysis.statistics import balanced_accuracy
    from pde_control.e10.protocol import NEAR_LIMIT
    from pde_control.e11.analysis.rules import risk_limits

    config_path = "configs/frozen/documents/docs/e11/analysis/oned_config.json"
    e11_config = json.loads((Path(__file__).resolve().parents[1] / config_path).read_bytes())
    kappa_lower = e11_config["thresholds"]["kappa_lower"]

    e10 = source_csv("e10_units")
    e10_claim = source_csv("e10_claim_status")
    mpc_claim = source_csv("e10_mpc_claim_status")
    e11_claim = source_csv("e11_claim_status")
    e11_units = records("figures/E11/units.csv")
    e11_m = records("figures/E11_1D_analysis/measures.csv")
    e11_by_key = {(r["unit_id"], r["controller"]): r for r in e11_m}
    e10_natural = [r for r in e10 if r["controller__metadata"] == "DPC" and r["arm__design"] == "natural"]
    e11_natural = [r for r in e11_units if r["controller"] == "DPC"]
    for name, rows, unit, cluster, src in (
        ("primary", e10_natural, "unit_id__metadata", "cluster_id__metadata", "paper_sources/e10_units.csv"),
        ("fresh", e11_natural, "unit_id", "cluster_id", "figures/E11/units.csv"),
    ):
        record(f"{name}.surrogates", len({r[unit] for r in rows}), src)
        record(f"{name}.clusters", len({r[cluster] for r in rows}), src)

    positive = [r for r in e11_natural if float(r["sigma"]) > 0]
    record("table3.alternate_loss_limit", ALTERNATE_NEAR_OPTIMAL_LOSS,
           "pde_control/e10/protocol.py; paper specification for fixed normalized loss")
    record("setup.policy_loss_cap", 2, "pde_control/e10/protocol.py")
    record("setup.query_top_norm_fraction", 1 / 4, "pde_control/e10/readings.py:truth_readings")
    record("fresh.excited_clusters", len({r["cluster_id"] for r in positive}), "figures/E11/units.csv")
    record("fig4.allowed_harmful_clusters", risk_limits(0, result["fresh.excited_clusters"]["value"])[1],
           "pde_control/e11/analysis/rules.py; figures/E11/units.csv")
    record("fresh.routine_clusters", len({r["cluster_id"] for r in e11_natural if float(r["sigma"]) == 0}),
           "figures/E11/units.csv")

    b = records("figures/E10/B/units.csv")
    bm = records("figures/E10/B/measures.csv")
    selected_clusters = defaultdict(set)
    for row in b:
        if row["controller__metadata"] == "DPC" and row["arm__design"] == "natural":
            cell = row["platform__metadata"], row["backbone__metadata"]
            selected_clusters[cell].add(row["cluster_id__metadata"])
    group_sizes = [len(selected_clusters[p, family]) for p in PLATFORMS for family in ("DeepONet", "FNO")]
    record("intervention.selection.min_clusters_per_platform_backbone", min(group_sizes), "figures/E10/B/units.csv")
    record("intervention.selection.max_clusters_per_platform_backbone", max(group_sizes), "figures/E10/B/units.csv")
    open_error = {(r["unit_id__metadata"], r["controller__metadata"]): r["e1__truth"] for r in bm}
    for method in ("LR", "DPC"):
        for arm in ("natural", "repair_response", "repair_state"):
            subset = [r for r in b if r["controller__metadata"] == method and r["arm__design"] == arm]
            key = f"intervention.{method}.{arm}"
            record(f"{key}.size", len(subset), "figures/E10/B/units.csv")
            record(f"{key}.harmful", sum(truth(r["harmful__truth"]) for r in subset), "figures/E10/B/units.csv")
            for category in ("safe_suboptimal", "old_policy_tie"):
                record(f"{key}.{category}", sum(r["ruler_b__truth"] == category for r in subset),
                       "figures/E10/B/units.csv")
            record(f"{key}.near_registered", sum(r["ruler_b__truth"] == "near_optimal" for r in subset),
                   "figures/E10/B/units.csv")
            record(f"{key}.unique_clusters", len({r["cluster_id__metadata"] for r in subset}),
                   "figures/E10/B/units.csv")
            record(f"{key}.near_registered_unique_clusters",
                   len({r["cluster_id__metadata"] for r in subset if r["ruler_b__truth"] == "near_optimal"}),
                   "figures/E10/B/units.csv")

            alternate_near = [
                r for r in subset if r["j__truth"] and not truth(r["truth_diverged__truth"]) and
                float(r["j__truth"]) - float(r["j_ref__truth"]) <=
                ALTERNATE_NEAR_OPTIMAL_LOSS * (float(r["j_old__truth"]) - float(r["j_ref__truth"]))
            ]
            record(f"{key}.near_alternate", len(alternate_near), "figures/E10/B/units.csv")
            record(f"{key}.near_alternate_unique_clusters", len({r["cluster_id__metadata"] for r in alternate_near}),
                   "figures/E10/B/units.csv")
            e1 = [open_error.get((r["unit_id__metadata"], method)) for r in subset]
            record(f"{key}.median_open_loop_error", median_observed(e1), "figures/E10/B/measures.csv")
            for p in PLATFORMS:
                cells = [r for r in subset if r["platform__metadata"] == p]
                record(f"{key}.{p}.near", sum(r["ruler_b__truth"] == "near_optimal" for r in cells),
                       "figures/E10/B/units.csv")
                record(f"{key}.{p}.near_by_backbone", {
                    family: [sum(r["ruler_b__truth"] == "near_optimal" for r in cells if r["backbone__metadata"] == family),
                             sum(r["backbone__metadata"] == family for r in cells)]
                    for family in sorted({r["backbone__metadata"] for r in cells})
                }, "figures/E10/B/units.csv")

    for field, deviation in normalized_fig2_deviations(e11_m).items():
        value, scope = deviation
        record(f"mechanism.fig2.{field}.max_fractional_deviation", value,
               f"figures/E11_1D_analysis/measures.csv; normalize by {scope} LOG0 median")
    for name, value in p2_field_summary().items():
        record(f"fig5.{name}", value, "figures/pde/P2.npz")
    field_logs = source_json("p2_export_identity")["logs"]
    record("fig5.distinct_logging_clusters", len({log["cluster_id"] for log in field_logs.values()}),
           "paper_sources/p2_export_identity.json")
    record("fig5.shared_logging_seed_index",
           len({log["cluster_id"].rsplit("/", 1)[-1] for log in field_logs.values()}) == 1,
           "paper_sources/p2_export_identity.json")
    for band in ("log0", "log4"):
        record(f"fig5.{band}.sigma", field_logs[band]["sigma"], "paper_sources/p2_export_identity.json")
    outcomes = {(row["unit_id"], row["controller"]): row for row in e11_units}
    decision_rows = source_csv("e11_decisions")
    safe_repairs = set()
    for row in decision_rows:
        if (row["information"], row["rule"], row["tier"], row["selected_controller__free"]) != (
            "free", "debiased_LR", "LOG4", "corrected_LR"
        ):
            continue
        natural = outcomes.get((row["unit_id"], "DPC"), {})
        corrected = outcomes.get((row["unit_id"], "corrected_LR"), {})
        if truth(natural.get("harmful__truth")) and corrected.get("harmful__truth") == "False":
            safe_repairs.add((row["platform"], row["cluster_id"]))
    record("fig5.P4_eligible_top_excitation_clusters", sum(p == "P4" for p, _ in safe_repairs),
           "figures/E11/units.csv + paper_sources/e11_decisions.csv")

    by_platform = source_csv("e11_kappa")
    for p in PLATFORMS:
        main = one(e10_claim, claim="C1.1", scope=p, line="main")
        fields(f"primary.ba.{p}.DPC", main, {
            "cluster_holdout_ba": "point",
            "cluster_holdout_ba_low": "low95",
            "cluster_holdout_ba_high": "high95",
        }, "paper_sources/e10_claim_status.csv")
        if p != "P1":
            for method, row, src in (
                ("state", one(e10_claim, claim="C1.1", scope=p, line="state_error_alone"), "e10_claim_status"),
                ("MPC", one(mpc_claim, claim="C1.1", scope=p, line="MPC_FNO"), "e10_mpc_claim_status"),
            ):
                fields(f"primary.ba.{p}.{method}", row, {"ba": "point"}, f"paper_sources/{src}.csv")

        subset = [
            (row, optional_number(row["j_old__truth"]), optional_number(row["j_ref__truth"]))
            for row in positive if row["platform"] == p
        ]
        stable_references = {(old, ref) for _, old, ref in subset if old is not None and ref is not None}
        if len(stable_references) > 1:
            raise ValueError(f"Inconsistent reference costs for {p}")
        j_old, j_ref = next(iter(stable_references), (None, None))
        gap = (j_old - j_ref) / j_ref if j_old is not None and j_ref not in (None, 0) else None
        record(f"table3.{p}.gap", gap, "figures/E11/units.csv")
        record(f"table3.{p}.equivalent", NEAR_LIMIT / gap if gap else None, "figures/E11/units.csv")
        pairs = []
        if gap is not None and gap > 0:
            for row, old, ref in subset:
                j = optional_number(row["j__truth"])
                diverged = truth(row["truth_diverged__truth"])
                if not row["ruler_b__truth"] or (not diverged and None in (j, old, ref)):
                    continue
                measure = e11_by_key.get((row["unit_id"], row["controller"]), {})
                kappa = optional_number(measure.get("kappa__free"))
                predicted = truth(measure.get("eligible__free")) and kappa is not None and kappa >= kappa_lower
                alternative = not diverged and (j - ref) / (old - ref) <= ALTERNATE_NEAR_OPTIMAL_LOSS
                pairs.append((alternative, predicted))
        # The table gives cohort counts and scores, without an observed-subset denominator.
        complete = bool(pairs) and len(pairs) == len(subset)
        record(f"table3.{p}.alternate_count", sum(target for target, _ in pairs) if complete else None,
               "figures/E11/units.csv")
        labels, forecasts = zip(*pairs) if complete else ((), ())
        record(f"table3.{p}.alternate_ba", balanced_accuracy(labels, forecasts),
               "figures/E11/units.csv + figures/E11_1D_analysis/measures.csv")
        columns = {
            "balanced_accuracy__truth": "registered_ba", "low95__truth": "low95", "high95__truth": "high95",
            "near_optimal__truth": "registered_count",
        }
        kappa_rows = [row for row in by_platform if row["platform"] == p and row["sigma"] == "positive"]
        if len(kappa_rows) > 1:
            raise ValueError(f"Duplicated kappa summary for {p}")
        kappa_summary = (kappa_rows or [dict.fromkeys(columns)])[0]
        for column, key in columns.items():
            cast = int if key == "registered_count" else float
            record(f"table3.{p}.{key}", optional_number(kappa_summary[column], cast), "paper_sources/e11_kappa.csv")
        routine = [r for r in e11_m if r["platform"] == p and r["controller"] == "DPC" and r["tier"] == "LOG0"]
        high = [r for r in e11_m if r["platform"] == p and r["controller"] == "DPC" and r["tier"] == "LOG4"]
        for name in ("c__truth", "e1__free", "state_error__truth"):
            baseline = median_observed(r[name] for r in routine)
            excited = median_observed(r[name] for r in high)
            record(f"mechanism.{p}.{name}.routine", baseline, "figures/E11_1D_analysis/measures.csv")
            record(f"mechanism.{p}.{name}.high", excited, "figures/E11_1D_analysis/measures.csv")

    prediction_statuses = [STATUS[row["status__truth"]] for row in e11_claim
                           if row["claim"] == "C2.2′b" and row["method"] == "DPC" and row["sigma"] == "positive"]
    record("gate.kappa.passing_platforms", prediction_statuses.count("pass"), "paper_sources/e11_claim_status.csv")
    record("gate.kappa.platforms", len(prediction_statuses), "paper_sources/e11_claim_status.csv")
    record("policy.practical_protection.selected_reading", practice_reading(),
           "pde_control/e11/analysis/rules.py:choose_practice_rule; E11 unit and measure exports")

    readouts = source_csv("e11_equal_deployments")
    gate_main = {}
    for method in ("LR", "DPC"):
        main, missing = main_gate_rows(readouts, method)
        gate_main[method] = (main, missing)
        matched = main[0] if main else defaultdict(lambda: None)
        prefix = f"gate.{method}"
        fields(prefix, matched, {"rho_harmful__truth": "harm_admitted", "total_harmful__truth": "harm_total",
                                "rho_safe_released__truth": "safe_admitted", "safe_total__truth": "safe_total"}, "paper_sources/e11_equal_deployments.csv", int)
        fields(prefix, matched, {"rho_safe_fraction__truth": "safe_fraction"}, "paper_sources/e11_equal_deployments.csv")
        effects = observed_numbers(r["comparator_expected_harmful__truth"] for r in main)
        record(f"{prefix}.practice_harm_min", min(effects, default=None), "paper_sources/e11_equal_deployments.csv")
        record(f"{prefix}.practice_harm_max", max(effects, default=None), "paper_sources/e11_equal_deployments.csv")
        record(f"{prefix}.main_passes", sum(truth(r["comparison_pass__truth"]) for r in main), "paper_sources/e11_equal_deployments.csv")
        record(f"{prefix}.main_p_max", max(observed_numbers(r["one_sided_sign_p__truth"] for r in main), default=None),"paper_sources/e11_equal_deployments.csv")
        for variant in sorted({r["variant"] for r in readouts} - {"main"}):
            rows = [r for r in readouts if r["scope"] == "ALL" and r["method"] == method and r["variant"] == variant]
            record(f"{prefix}.{variant}.passes", sum(truth(r["comparison_pass__truth"]) for r in rows), "paper_sources/e11_equal_deployments.csv")
            if values := [float(r["excess_fraction__truth"]) for r in rows if r["excess_fraction__truth"]]:
                record(f"{prefix}.{variant}.excess_range", [min(values), max(values)], "paper_sources/e11_equal_deployments.csv")
        sigma_comparator = one(readouts, scope="ALL", method=method, variant="sigma")
        record(f"{prefix}.nominal_sigma_harm", optional_number(sigma_comparator["comparator_expected_harmful__truth"]),
               "paper_sources/e11_equal_deployments.csv")
        all_model = [r for r in e11_units if r["controller"] == method and float(r["sigma"]) > 0]
        selected = [
            r for r in all_model
            if (ope := optional_number(e11_by_key.get((r["unit_id"], method), {}).get("ope_design__free"))) is not None
            and ope < 1
        ]
        record(f"{prefix}.natural_ope_harm_admitted", sum(truth(r["harmful__truth"]) for r in selected),
               "figures/E11/units.csv + figures/E11_1D_analysis/measures.csv")
        record(f"{prefix}.natural_ope_safe_admitted", sum(r["harmful__truth"] == "False" for r in selected),
               "figures/E11/units.csv + figures/E11_1D_analysis/measures.csv")

    by_tier_effects = [
        float(r["excess_fraction__truth"]) for r in readouts
        if r["scope"] == "ALL" and r["variant"] == "by_tier" and r["excess_fraction__truth"]
    ]
    record("gate.by_tier.excess_fraction.min", min(by_tier_effects, default=None), "paper_sources/e11_equal_deployments.csv")
    record("gate.by_tier.excess_fraction.max", max(by_tier_effects, default=None), "paper_sources/e11_equal_deployments.csv")

    estimates = [r for r in source_csv("e11_response_estimates") if r["tier"] != "LOG0" and r["backbone"] == "ALL"]
    for name, rows in (("P2", [r for r in estimates if r["platform"] == "P2"]),
                       ("others", [r for r in estimates if r["platform"] != "P2"])):
        values = observed_numbers(r["median_corrected_c__truth"] for r in rows)
        record(f"gate.corrected_c.{name}.min", min(values, default=None), "paper_sources/e11_response_estimates.csv")
        record(f"gate.corrected_c.{name}.max", max(values, default=None), "paper_sources/e11_response_estimates.csv")
    for method in ("LR", "DPC"):
        total = result[f"gate.{method}.harm_total"]["value"]
        admitted = result[f"gate.{method}.harm_admitted"]["value"]
        record(f"gate.{method}.harm_rejected", total - admitted if None not in (total, admitted) else None,
               "paper_sources/e11_equal_deployments.csv")
    deployed_interventions = "intervention.DPC.repair_response"
    for p in ("P3", "P4"):
        by_family = result[f"{deployed_interventions}.{p}.near_by_backbone"]["value"]
        tally = by_family.get("DeepONet", [0, 0])
        record(f"{deployed_interventions}.{p}.size", sum(size for _, size in by_family.values()),
               "figures/E10/B/units.csv")
        record(f"{deployed_interventions}.{p}.DeepONet.near", tally[0], "figures/E10/B/units.csv")
        record(f"{deployed_interventions}.{p}.DeepONet.size", tally[1], "figures/E10/B/units.csv")


    policies = source_csv("e11_policy_endpoints")
    gate_policy = one(policies, scope="ALL", sigma="all", rule="rho_LR")
    fields("policy.rho_LR.all", gate_policy, {
        "positive_sigma_safe_available__truth": "safe_valid_LR",
        "positive_sigma_safe_released__truth": "safe_valid_LR_released",
        "positive_sigma_potential_harmful_clusters__truth": "naturally_harmful_clusters",
        "unknown_harm_outcomes__truth": "unknown_harm_outcomes",
    }, "paper_sources/e11_policy_endpoints.csv", int)
    fields("policy.rho_LR.all", gate_policy, {
        "positive_sigma_safe_release_fraction__truth": "safe_valid_LR_release_fraction",
    }, "paper_sources/e11_policy_endpoints.csv")
    corrected_policy = one(policies, scope="ALL", sigma="all", rule="debiased_LR")
    fields("policy.debiased_LR.all", corrected_policy, {
        "unknown_harm_outcomes__truth": "unknown_harm_outcomes",
    }, "paper_sources/e11_policy_endpoints.csv", int)
    record("setup.transfer_min_safe_release", 0.5, "pde_control/e11/analysis/rules.py:safety_claim")
    record("setup.redesign_min_non_tied_pairs", 5, "pde_control/e11/analysis/prediction.py:paired_redesign_table")
    positive_summary = {
        (row["scope"], row["rule"]): row for row in policies if row["sigma"] == "positive"
    }
    deployment = positive_summary.get(("ALL", "debiased_LR"), {})
    for column in ("deployment_count", "positive_sigma_models"):
        record(f"policy.debiased_LR.positive.{column}", optional_number(deployment.get(column), int),
               "paper_sources/e11_policy_endpoints.csv")
    dpc_harm_by_platform = {
        p: int(positive_summary.get((p, "debiased_DPC"), {}).get("harmful_clusters__truth", 0))
        for p in PLATFORMS
    }
    record("policy.debiased_DPC.positive.harmful_P2", dpc_harm_by_platform["P2"], "paper_sources/e11_policy_endpoints.csv")
    record("policy.debiased_DPC.positive.harmful_other_platforms",
           sum(count for p, count in dpc_harm_by_platform.items() if p != "P2"),
           "paper_sources/e11_policy_endpoints.csv")
    for row in policies:
        if row["scope"] != "ALL" or row["sigma"] == "zero":
            continue
        key = f"policy.{row['rule']}.{row['sigma']}"
        fields(key, row, {"harmful_clusters__truth": "harmful",
                          "zero_sigma_harmful_clusters__truth": "routine_harmful"}, "paper_sources/e11_policy_endpoints.csv", int)
        fields(key, row, {"positive_sigma_deployment_fraction": "deployed",
                          "fraction_of_improvement_to_reference__truth": "improvement",
                          "upper95_positive_sigma_denominator__truth": "harm_upper95"},
               "paper_sources/e11_policy_endpoints.csv")
        if row["sigma"] == "all" and ("ALL", row["rule"]) not in positive_summary:
            empty_harms = 0 if int(row["positive_sigma_models"]) == 0 else None
            for metric, value in (("harmful", empty_harms), ("routine_harmful", 0),
                                  ("deployed", None), ("improvement", None), ("harm_upper95", None)):
                record(f"policy.{row['rule']}.positive.{metric}", value, "paper_sources/e11_policy_endpoints.csv")
    for rule_name in ("debiased_LR", "debiased_DPC", "debiased_best", "always_LR", "rho_LR"):
        rows = [r for r in source_csv("e11_decisions") if r["rule"] == rule_name and float(r["sigma"]) > 0]
        clusters = {r["cluster_id"] for r in rows}
        any_deployed = {r["cluster_id"] for r in rows if (r["selected_controller__free"] or r["selected_controller__truth"]) not in ("", None, "old")}
        record(f"policy.{rule_name}.positive.cluster_any_deployed", len(any_deployed), "paper_sources/e11_decisions.csv")
        record(f"policy.{rule_name}.positive.cluster_any_deployed_fraction", len(any_deployed) / len(clusters) if clusters else None,
               "paper_sources/e11_decisions.csv")
    loss_intervals = source_csv("e11_policy_loss_intervals")
    record("policy.loss_difference.interval_count", len(loss_intervals), "paper_sources/e11_policy_loss_intervals.csv")
    for row in loss_intervals:
        fields(f"policy.loss_difference.{row['sigma']}.{row['comparator']}", row, {
            "mean_difference__truth": "mean", "low95__truth": "low95", "high95__truth": "high95"
        }, "paper_sources/e11_policy_loss_intervals.csv")
    record("policy.loss_difference.max_upper95", max(observed_numbers(r["high95__truth"] for r in loss_intervals), default=None),
           "paper_sources/e11_policy_loss_intervals.csv")
    unchecked = result["policy.unchecked_corrected_LR.positive.improvement"]["value"]
    checked = result["policy.debiased_LR.positive.improvement"]["value"]
    record("policy.unchecked_corrected_LR.positive.improvement_gain_over_checked",
           unchecked - checked if None not in (unchecked, checked) else None, "paper_sources/e11_policy_endpoints.csv")


    pair_fields = {"finite_pairs__truth": "pairs", "improved__truth": "improved",
                   "worsened__truth": "worsened", "new_harm_models__truth": "new_harm"}
    for method in ("LR", "DPC"):
        rows = [r for r in source_csv("e11_paired_redesign") if r["method"] == method and r["scope"] == "platform_backbone"]
        record(f"pairs.{method}.passing_cells", sum(r["status__truth"] == "预注册检验通过" for r in rows),
               "paper_sources/e11_paired_redesign.csv")
        record(f"pairs.{method}.cells", len(rows), "paper_sources/e11_paired_redesign.csv")
        record(f"pairs.{method}.minimum_observed_non_ties",
               min((int(row["improved__truth"]) + int(row["worsened__truth"]) for row in rows), default=None),
               "paper_sources/e11_paired_redesign.csv")
        for col, suffix in pair_fields.items():
            record(f"pairs.{method}.{suffix}", sum(int(r[col]) for r in rows), "paper_sources/e11_paired_redesign.csv")
    fields("pairs.DPC.P2.DeepONet", one(source_csv("e11_paired_redesign"),
                                      method="DPC", scope="platform_backbone", platform="P2", backbone="DeepONet"),
           pair_fields, "paper_sources/e11_paired_redesign.csv", int)

    assigned_doses = {float(row["dose__design"]) for row in source_csv("e10_c_units")
                      if row["arm__design"] == "dose"}
    doses = sorted(assigned_doses | {0., 1.})
    for index, dose in enumerate(doses):
        record(f"dose.grid.{index}", dose, "paper_sources/e10_c_units.csv + pde_control/e10/analysis/claims.py")
    record("dose.double.episode_fraction", doses[1], "pde_control/e10/analysis/claims.py; pooled_budget")
    record("dose.double.budget_multiplier", 2, "pde_control/e10/production_data.py; pde_control/e10/experiment_c.py")
    for p in PLATFORMS:
        row = one(e10_claim, claim="C3.2", scope=p, line="dose_main")
        record(f"dose.{p}.p", optional_number(row["p"]), "paper_sources/e10_claim_status.csv")
        repeat = one(e10_claim, claim="C3.2", scope=p, line="dose_FNO_repeat")
        record(f"dose.{p}.FNO_repeat.p", optional_number(repeat["p"]), "paper_sources/e10_claim_status.csv")
    record("dose.double.p", optional_number(one(e10_claim, claim="C3.2", scope="P1+P2+P3+P4", line="pooled_budget")["p"]),
           "paper_sources/e10_claim_status.csv")
    for method in ("DPC", "PESS"):
        rowset = [r for r in e10 if r["controller__metadata"] == method and r["arm__design"] == "natural"]
        record(f"pessimism.{method}.harmful", sum(truth(r["harmful__truth"]) for r in rowset), "paper_sources/e10_units.csv")

    old_auc = one(e10_claim, claim="C2.2", scope="P3+P4", line="main", method="LR", main_reading="D0_risk")
    record("legacy.D0_auc", optional_number(old_auc["auc"]), "paper_sources/e10_claim_status.csv")
    record("legacy.ope_auc", json.loads(old_auc["comparator_results"] or "{}").get("ope_design", {}).get("baseline", {}).get("auc"), "paper_sources/e10_claim_status.csv")
    legacy_reads = legacy_within_platform_family_auc(e10, source_csv("e10_measures"))
    for name, macro, pooled, strata in legacy_reads:
        source = "paper_sources/e10_{units,measures}.csv; matched valid natural LR, per-PDE and family"
        record(f"legacy.{name}_within_stratum_auc", macro, source + ", macro-average")
        record(f"legacy.{name}_pair_weighted_auc", pooled, source + ", pair-weighted")
        record(f"legacy.{name}_within_stratum_auc_layers", strata, source)
    frozen_gate = one(e10_claim, claim="C2.3", scope="P3+P4", line="main")
    fields("legacy.transfer", frozen_gate, {"released_harm": "harmful", "n": "clusters"}, "paper_sources/e10_claim_status.csv", int)
    record("gate.main.required_comparisons", 2 * len(PRACTICAL), "pde_control/e11/analysis/prediction.py")
    record("gate.main.passing_comparisons", sum(result[f"gate.{name}.main_passes"]["value"] for name in ("LR", "DPC")),
           "paper_sources/e11_equal_deployments.csv")
    for row in e11_claim:
        if row["scope"] != "ALL":
            continue
        if row["claim"] == "C2.2′a":
            record(f"gate.{row['method']}.additional_pass", truth(row["both_additional_pass__truth"]),
                   "paper_sources/e11_claim_status.csv")
            method = row["method"]
            status = STATUS[row["status__truth"]]
            main, missing = gate_main[method]
            if missing:
                status = "inconclusive"
            elif status == "pass":
                pooled = one(main, reading="e1")
                harmful = optional_number(pooled["total_harmful__truth"], int)
                unknown = optional_number(pooled["unknown_outcomes__truth"], int)
                safe_release = optional_number(pooled["rho_safe_fraction__truth"])
                limits = e11_config["matching"]
                if unknown != 0 or harmful is None or harmful < limits["minimum_harmful_models"]:
                    status = "inconclusive"
                elif (safe_release is None or safe_release < limits["minimum_safe_release_fraction"]
                      or result[f"gate.{method}.main_passes"]["value"] != len(PRACTICAL)):
                    status = "fail"
            record(f"gate.{method}.pooled_verdict", status, "paper_sources/{e11_claim_status,e11_equal_deployments}.csv")

    record("policy.debiased_LR.all.reported_verdict", mitigation_verdict(gate_policy, corrected_policy, loss_intervals),
           "pde_control/e11/analysis/rules.py:safety_claim; paper_sources/{e11_policy_endpoints,e11_policy_loss_intervals}.csv")

    historical = source_json("e10_theory_price_diagnostics")["third_all"]["H1"]
    record("theory.primary.response_hits", historical["metrics"]["response"]["hit"], "paper_sources/e10_theory_price_diagnostics.json")
    record("theory.primary.priced_harmful", historical["finite"], "paper_sources/e10_theory_price_diagnostics.json")
    record("theory.primary.harmful", historical["known"], "paper_sources/e10_theory_price_diagnostics.json")
    w2_source = theory_source("W2", "paper_sources/e11_theory_price_diagnostics.json")
    for key, (hits, total, _) in w2_predictions().items():
        record(f"theory.{key}.hits", hits, w2_source)
        record(f"theory.{key}.total", total, w2_source)
    kappa_score = theory_score(
        "W5", lambda: source_json("e11_theory_kappa_prediction")
    )
    kappa_summary = kappa_score.get("positive_BA_4_platforms", kappa_score)
    w5_source = theory_source("W5", "paper_sources/e11_theory_kappa_prediction.json")
    for result_key, source_key in (("hits", "passed"), ("total", "scored")):
        record(f"theory.kappa.{result_key}", kappa_summary[source_key], w5_source)
    archived_theory = source_json("e11_theory_learning_and_certificate")
    learning = theory_score("learning_W3", lambda: archived_theory["W3"])
    w6 = theory_score("W6_log_interval", lambda: archived_theory["W6.2"])
    certificate_archive = "paper_sources/e11_theory_learning_and_certificate.json"
    learning_source = theory_source("learning_W3", certificate_archive)
    for result_key, source_key in (("hits", "tol_hits"), ("total", "scored"), ("required", "required_cells")):
        record(f"theory.learning.{result_key}", learning["groups"]["A"][source_key], learning_source)
    p1_score = theory_score("P1_certificate", lambda: source_json("e11_theory_p1_log_certificate"))
    p1 = p1_score.get("summary", p1_score)
    p1_source = theory_source("P1_certificate", "paper_sources/e11_theory_p1_log_certificate.json")
    w6_source = theory_source("W6_log_interval", certificate_archive)
    fresh_nonlinear = theory_score("W6_nonlinear", lambda: None, optional=True)
    nonlinear_pooled = nonlinear_w6_scores() if fresh_nonlinear is None else {
        method: fresh_nonlinear[f"{method}/ALL"]["matched_safe_rate_delta"] for method in ("LR", "DPC")
    }
    nonlinear_source = (
        "theory/data/{A,step1,intervals}.csv; W6.2 globally matched P2–P4 at the observed harm budget"
        if fresh_nonlinear is None else "theory-score-root/W6_nonlinear.json"
    )
    for method in ("LR", "DPC"):
        record(f"theory.W6.{method}.safe_fraction_delta", w6[f"{method}/ALL"]["matched_safe_rate_delta"],
               w6_source)
        record(f"theory.W6.{method}.pooled_platform_count",
               sum(f"{method}/{p}" in w6 for p in PLATFORMS), w6_source)
        rows = [w6[f"{method}/{p}"] for p in PLATFORMS[1:]]
        safe = sum(r["safe"] for r in rows)
        known = all(r["matched_safe_rate_delta"] is not None for r in rows if r["safe"])
        delta = (sum(r["matched_safe_rate_delta"] * r["safe"] for r in rows if r["safe"]) / safe
                 if safe and known else None)
        record(f"theory.W6.{method}.nonlinear_weighted_delta", delta,
               f"{w6_source}; descriptive sum of stratum-specific equal-harm deltas")

        record(f"theory.W6.{method}.nonlinear_globally_matched_delta", nonlinear_pooled[method],
               nonlinear_source)
        for key in ("safe_known", "harm_known", "admitted_safe", "admitted_harmful"):
            raw = p1[method][key]
            if isinstance(raw, list):
                first, last = raw
                if first == last:
                    raw = first
            record(f"theory.P1.{method}.{key}", raw, p1_source)
    from theory.counterexample import r2

    exact = r2()
    if exact != source_json("e4_exact_witness"):
        raise ValueError("Exact witness differs from the archive")
    old_gain = Fraction(-1)
    incumbent = 5 + old_gain ** 2 + (Fraction(1, 2) + old_gain) ** 2
    record("theory.counterexample.incumbent.cost", str(incumbent), "theory/counterexample.py; Appendix E.4 incumbent gain -1")
    frozen_e10 = json.loads((Path(__file__).resolve().parents[1] /
                             "configs/frozen/documents/docs/e10/preregistration/analysis_config.json").read_bytes())
    record("setup.e10_ensemble_penalty_weight", frozen_e10["lambda"],
           "configs/frozen/documents/docs/e10/preregistration/analysis_config.json")
    true_response = (0, 1, 0)
    response_norm_squared = sum(component ** 2 for component in true_response)
    for label, branch in (("plus", "1"), ("minus", "-1")):
        fitted_response = (0, Fraction(1, 2), int(branch))
        agreement = sum(a * b for a, b in zip(fitted_response, true_response)) / response_norm_squared
        record(f"theory.counterexample.{label}.response_agreement", str(agreement), "theory/counterexample.py")
        cost = Fraction(exact[branch]["total"])
        record(f"theory.counterexample.{label}.gain", exact[branch]["gain"], "theory/counterexample.py")
        record(f"theory.counterexample.{label}.cost", str(cost), "paper_sources/e4_exact_witness.json")
        record(f"theory.counterexample.{label}.relative_change", float(cost / incumbent - 1), "paper_sources/e4_exact_witness.json")
    resource = source_json("resource_numbers")
    for key, item in resource.items():
        record(f"resources.{key}", item["value"], item["source"])
    for dimension in ("cpu", "gpu"):
        key = f"{dimension}_h"
        record(f"resources.total_{key}", sum(resource[f"{batch}_{key}"]["value"] for batch in (
            "gating", "qualification", "primary", "explore", "fresh"
        )), "paper_sources/resource_numbers.json; the MPC subset is already counted in E10 primary")

    record("setup.P3.length_over_pi", source_json("platforms")["P3"]["specification"]["length"] / pi,
           "paper_sources/platforms.json")
    matching = e11_config["matching"]
    for key in ("minimum_extra_harm_fraction", "minimum_safe_release_fraction",
                "minimum_harmful_models", "minimum_non_tied_clusters"):
        record(f"setup.matching.{key}", matching[key], "configs/frozen/documents/docs/e11/analysis/oned_config.json")
    for p, item in source_json("platforms").items():
        for tier, sigma in zip(("low", "mid", "high"), item["sigma"]):
            record(f"setup.{p}.sigma_{tier}", sigma, "paper_sources/platforms.json")
        for key, value in item["specification"].items():
            if isinstance(value, (int, float)):
                record(f"setup.{p}.{key}", value, "paper_sources/platforms.json")
    for key, item in source_json("setup_numbers").items():
        record(f"setup.{key}", item["value"], item["source"])
    return result


def normalized_fig2_deviations(measurements):
    """Largest LOG-tier shift from routine held-out or state-part error."""
    tiers = ("LOG0", "LOG2", "LOG3", "LOG4")
    scope = {"e1__free": "platform × backbone", "state_error__truth": "platform"}
    by = defaultdict(list)
    for row in measurements:
        if row["controller"] != "DPC" or row["tier"] not in tiers:
            continue
        for name in scope:
            if row[name]:
                family = row["backbone"] if name == "e1__free" else "pooled"
                by[name, row["platform"], family, row["tier"]].append(float(row[name]))
    normalized = defaultdict(list)
    for (name, platform, family, tier), scores in by.items():
        baseline = by.get((name, platform, family, "LOG0"))
        routine = median(baseline) if baseline else None
        if routine:
            normalized[name, platform, tier].extend(score / routine for score in scores)
    return {
        name: (max((abs(median(scores) - 1) for (field, _, _), scores in normalized.items() if field == name),
                   default=None), group)
        for name, group in scope.items()
    }


def p2_field_summary():
    import numpy as np

    with np.load(FIGURES / "pde/P2.npz", allow_pickle=False) as arrays:
        baseline_bank, dpc_bank, _ = arrays["J"]
        baseline_initial, dpc_initial, lr_initial = arrays["J_initial"]
        log_scale = max(abs(arrays["log0_q"]).max(), abs(arrays["log4_q"]).max())
        closed_scale = abs(arrays["old_q"][:41]).max()
        return {
            "bank_natural_dpc_relative_cost": float(dpc_bank / baseline_bank - 1),
            "same_initial_natural_dpc_relative_cost": float(dpc_initial / baseline_initial - 1),
            "same_initial_corrected_lr_relative_cost": float(lr_initial / baseline_initial - 1),
            "shared_log_panel_scale": float(log_scale),
            "shared_closed_loop_panel_scale": float(closed_scale),
        }


def nonlinear_w6_scores():
    """Re-match the P2–P4 subset at one shared harm quota per controller."""
    from theory.verify import DATA
    from score_geometry import certificate
    from score_w2 import indexed
    from score_w5 import read

    rows = [row for row in read(DATA / "A.csv") if row["platform"] in PLATFORMS[1:]]
    models = indexed(read(DATA / "step1.csv"), lambda row: row["unit_id"])
    scores = certificate(rows, models, read(DATA / "intervals.csv"))
    return {method: scores[f"{method}/ALL"]["matched_safe_rate_delta"] for method in ("LR", "DPC")}


def legacy_within_platform_family_auc(units, measures):
    """Descriptive Appendix B AUC; each platform × family contributes one AUC."""
    from pde_control.e10.analysis.statistics import stratified_auc

    lookup = {
        (row["unit_id__metadata"], row["controller__metadata"]): row
        for row in measures
    }
    groups = defaultdict(list)
    for row in units:
        if (row["arm__design"], row["controller__metadata"]) != ("natural", "LR"):
            continue
        measure = lookup[(row["unit_id__metadata"], "LR")]
        if measure["D0_status__free"] != "complete" or not measure["D0__free"] or not row["harmful__truth"]:
            continue
        d0 = float(measure["D0__free"])
        if not isfinite(d0):
            continue
        platform, backbone = row["platform__metadata"], row["backbone__metadata"]
        groups[platform, backbone].append({
            "platform": platform, "backbone": backbone, "D0": d0,
            "nominal_sigma": -float(row["sigma__design"]), "harmful": truth(row["harmful__truth"]),
            "design_failed": truth(row["design_failed__metadata"]),
        })
    layer = ("platform", "backbone")
    pooled_sample = [r for sample in groups.values() for r in sample]
    results = []
    for field in ("D0", "nominal_sigma"):
        fold = [stratified_auc(sample, field, layer=layer)["auc"] for sample in groups.values()]
        judged = [score for score in fold if score is not None]
        pooled = stratified_auc(pooled_sample, field, layer=layer)["auc"]
        results.append((field, mean(judged), pooled, len(judged)))
    return results


def observed_numbers(values):
    return [number for value in values if (number := optional_number(value)) is not None]


def median_observed(values):
    observations = observed_numbers(values)
    return median(observations) if observations else None


def write(out, tex):
    values = numbers()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(values, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    if tex is None:
        return
    tex.parent.mkdir(parents=True, exist_ok=True)
    commands = [
        r"% Generated by paper/numbers.py from the versioned result sources.",
        r"% Example: \PaperNumber{fresh.excited_clusters}. Ratios are written as raw values.",
        r"\providecommand{\PaperNumber}[1]{\csname pdepaper@\detokenize{#1}\endcsname}",
    ]
    for key, row in sorted(values.items()):
        value = row["value"]
        if type(value) not in (int, float, str):
            continue
        rendered = format(value, ".12g") if isinstance(value, float) else str(value)
        commands.append(r"\expandafter\def\csname pdepaper@\detokenize{"
                        + key + r"}\endcsname{" + rendered + "}")
    tex.write_text("\n".join(commands) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/paper/numbers.json"))
    parser.add_argument("--tex", type=Path)
    args = parser.parse_args()
    write(args.out, args.tex)


if __name__ == "__main__":
    main()
