"""Construct Tables 1–7 as CSV, JSON and LaTeX fragments."""

from argparse import ArgumentParser
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path

from .numbers import numbers
from .practice import practice_label
from .sources import PLATFORMS, ROOT, STATUS, main_gate_rows, one, source_csv, source_json, theory_score, w2_predictions


def format_number(value, spec=""):
    return format(value, spec) if value is not None else "unavailable"


def available(value):
    return value if value is not None else "unavailable"


def manuscript_tables():
    computed = numbers()

    def v(key):
        return computed[key]["value"]

    def r(key, places):
        return format_number(v(key), f".{places}f")

    def pct(key):
        value = v(key)
        if value is None:
            return "unavailable"
        percent = (Decimal(str(value)) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP)
        return f"{percent}%"

    specifications = source_json("platforms")
    table_1 = (
        ("Component", "Choice", "Purpose"),
        ("PDEs", "Linear/cubic reaction–diffusion (P1/P2), Burgers (P3), Kuramoto–Sivashinsky (P4)",
         "Linear, cubic, advective and chaotic dynamics"),
        ("Incumbent", "Conservative linear state feedback", "Improvement over an existing policy"),
        ("Data", f"Six tiers of {v('setup.transitions_training'):,} transitions; routine, three excitation levels, and two tiers of {v('setup.segment_steps')}-step episodes", "Gaussian dithering and brief transients"),
        ("Surrogates", "DeepONet, FNO and U-Net", "Architectures qualified on solver-generated logs"),
        ("Controllers", "LR and DPC; MPC with FNO", "Regression near logs and optimization through a surrogate"),
        ("Cohorts", f"Primary: {v('primary.surrogates')} surrogates and {v('primary.clusters')} clusters; fresh: {v('fresh.surrogates')} and {v('fresh.clusters')}",
         "The independently seeded log is the cluster"),
    )
    table_2 = [("PDE", "Equation and discretization", "Actuators", "Cost, initials and incumbent", "Excitation levels")]
    for p in PLATFORMS:
        data = specifications[p]
        spec = data["specification"]
        if p == "P1":
            dynamics = (
                f"Linear reaction–diffusion on [0,1], zero Dirichlet, reaction {v('setup.P1.reaction')}, "
                f"{spec['modes']} sine modes and dt={spec['dt']} with an exact zero-order hold"
            )
            order = ("first", "second", "third")
            centers = ", ".join(f"{v(f'setup.P1.actuator_center_{k}'):.2f}" for k in order)
            poles = ", ".join(f"{v(f'setup.P1.old_pole_{k}'):.2f}" for k in order)
            actuators = f"{v('setup.P1.actuator_count')} Gaussians at {centers} with width {v('setup.P1.actuator_width')}"
            costs = (
                f"Q=I64, R={v('setup.P1.action_weight'):.0e} I3. Unit-trace initial covariance "
                f"proportional to ((pi k)^2+{v('setup.P1.initial_covariance_shift')})"
                f"^{v('setup.P1.initial_covariance_power')}. Incumbent poles {poles}."
            )
        elif p == "P2":
            dynamics = f"P1 with a -{spec['beta']:g} u^3 term; {spec['points']} interior projection points; ETDRK4 / {spec['substeps']} substeps; dt={spec['dt']}"
            actuators = costs = "Same as P1"
        else:
            label = "Viscous Burgers, L=2 pi, viscosity .10" if p == "P3" else "Kuramoto–Sivashinsky, L=22"
            dynamics = f"{label}; {spec['points']} periodic points; Fourier ETDRK4; dt={spec['dt']}; {spec['substeps']} substeps"
            actuators = f"{spec['actuator_count']} equispaced periodic Gaussians, width {spec['actuator_width']:.2f}"
            costs = (f"Q=I64/64, R={spec['action_weight']:.3g} I{spec['actuator_count']}; initial RMS "
                     f"{spec['initial_rms']:.2f}, bandwidth {spec['initial_bandwidth']:g}; incumbent coefficient {spec['selected_old_gain_fraction']:.2f}")
        table_2.append((p, dynamics, actuators, costs, ", ".join(f"{x:g}" for x in data["sigma"])))
    table_3 = [
        ("PDE", "Gap", "Equivalent loss line", "Registered count",
         f"Loss <= {v('table3.alternate_loss_limit'):g} count", "Registered BA",
         f"Loss <= {v('table3.alternate_loss_limit'):g} BA"),
        *((p, r(f"table3.{p}.gap", 2), r(f"table3.{p}.equivalent", 2),
           available(v(f"table3.{p}.registered_count")), available(v(f"table3.{p}.alternate_count")),
           r(f"table3.{p}.registered_ba", 3), r(f"table3.{p}.alternate_ba", 3)) for p in PLATFORMS)
    ]
    table_4 = claim_table(v)
    # This design table describes the registered checks, regardless of which can be scored.
    table_5 = (
        ("Check", "Quantity", "Practice"),
        ("One-step and ten-step error", "Prediction error on held-out logs", "Model validation"),
        ("Ensemble disagreement on logs and rollouts", "Spread across five independently trained surrogates", "Model uncertainty"),
        ("Off-policy evaluation on the design surrogate and across the ensemble", "Predicted cost relative to the incumbent", "Off-policy evaluation"),
        ("Quadratic and neural fitted Q evaluation", "Model-free value of the policy (neural on P2–P4)", "Off-policy evaluation"),
        ("Action deviation", "Distance from logged actions", "Behavior regularization"),
        ("Excitation index", "Persistent excitation", "System identification"),
    )
    rules = (
        ("Keep the incumbent", "always_old"),
        ("Always natural LR", "always_LR"),
        ("Always natural DPC", "always_DPC"),
        (practice_label(), "practical_protection"),
        ("Original-readout gate", "D0_LR"),
        ("Rho gate", "rho_LR"),
        ("Corrected LR, no checks", "unchecked_corrected_LR"),
        ("Corrected DPC", "debiased_DPC"),
        ("Smaller rho of the two", "debiased_best"),
        ("Our rule: corrected LR", "debiased_LR"),
    )
    table_6 = [("Rule", "Excited harmful clusters", "Routine harmful clusters", "Deployed", "Improvement")]
    for label, key in rules:
        table_6.append((label, available(v(f"policy.{key}.positive.harmful")),
                        available(v(f"policy.{key}.all.routine_harmful")),
                        pct(f"policy.{key}.positive.deployed"), pct(f"policy.{key}.positive.improvement")))

    table_7 = theory_table(v)
    return {index: rows for index, rows in enumerate(
        (table_1, table_2, table_3, table_4, table_5, table_6, table_7), 1
    )}


def theory_table(v):
    from theory.frozen.verdicts import joint

    def forecast(key):
        return f"{v(f'theory.{key}.hits')} of {v(f'theory.{key}.total')}"

    def label(value):
        return "Hit" if value is True else "Miss" if value is False else "Inconclusive"

    w2 = w2_predictions()
    response = w2["response"][2]
    wrong_ope = w2["wrong_ope"][2]
    flipped_ope = w2["true_response_reject"][2]
    anchor = w2["redesigned_anchor"][2]

    def archived_w5():
        return json.loads((ROOT / "theory/data/W5_reference.json").read_bytes())

    w5 = theory_score("W5", archived_w5)
    fresh_w5 = bool(os.environ.get("PDE_PAPER_THEORY_SCORES"))
    kappa_prediction = "Balanced accuracy of kappa on each PDE within a tolerance"
    kappa = f"{forecast('kappa')} {'scored ' if fresh_w5 else ''}PDEs"
    platform_results = [(p, w5["kappa"][f"{p} all_positive"]) for p in PLATFORMS]
    for platform, result in platform_results:
        if result["joint_correct"] is False:
            direction = "higher" if result["BA"] > result["forecast"] else "lower"
            kappa += f"; {platform} {direction} than predicted"
        elif result["joint_correct"] is None:
            kappa += f"; {platform} unscored"
        elif fresh_w5:
            kappa += f"; {platform} hit"
    if fresh_w5:
        summary = w5["positive_BA_4_platforms"]
        kappa_prediction += f" (at least {summary['threshold']} of {len(PLATFORMS)} platforms)"
        kappa_verdict = label(summary["met"])
    elif any(result["joint_correct"] is None for _, result in platform_results):
        kappa_verdict = "Inconclusive"
    else:
        hits = v("theory.kappa.hits")
        kappa_verdict = "Hit" if hits == len(PLATFORMS) else "Partial" if hits else "Miss"

    def archived_w3():
        return source_json("e11_theory_learning_and_certificate")["W3"]

    learning = theory_score("learning_W3", archived_w3)["groups"]["A"]
    required = v("theory.learning.required")
    return (
        ("Sealed prediction", "Fresh-seed result", "Verdict"),
        ("Harmful natural DPC designs are response-dominated", forecast("response"), label(response)),
        ("Off-policy evaluation wrong admissions are response-dominated, and the true response flips them to rejections",
         f"{forecast('wrong_ope')}; {forecast('true_response_reject')}", label(joint(wrong_ope, flipped_ope))),
        ("Harmful corrected DPC designs on P2 with DeepONet are anchor-dominated",
         forecast("redesigned_anchor"), label(anchor)),
        (kappa_prediction, kappa, kappa_verdict),
        ("Response agreement c of each cell from the learning result", f"{forecast('learning')} cells; {required} required",
         label(learning["joint_met"])),
    )


def claim_table(v):
    from pde_control.e11.analysis.rules import FIXED

    primary = source_csv("e10_claim_status")
    mpc = source_csv("e10_mpc_claim_status")
    fresh = source_csv("e11_claim_status")

    def verdict(row):
        return STATUS[row["status__truth"] if "status__truth" in row else row["status"]]

    def status(rows, **criteria):
        return verdict(one(rows, **criteria))

    def by_platform(claim, line, sheet=primary):
        return "; ".join(f"{p} {status(sheet, claim=claim, scope=p, line=line)}" for p in PLATFORMS)

    response = by_platform("C1.1", "main")
    mpc_description = "On P2–P4, FNO MPC uses response agreement and on-graph state-part error."
    mpc_response = "; ".join(f"{p} {status(mpc, claim='C1.1', scope=p, line='MPC_FNO')}" for p in PLATFORMS[1:])
    excitation = by_platform("C1.3", "sigma_main")
    coverage = by_platform("C1.3", "coverage_main")
    pollution = one(primary, claim="C1.3", line="pollution_main")
    contamination = verdict(pollution)
    if pollution["scope"] != "P1+P3":
        contamination += f" ({pollution['scope']})"
    mechanism = "; ".join((
        "P1 DeepONet " + status(primary, claim="C1.2", scope="P1", line="main"),
        "P1 FNO " + status(primary, claim="C1.2", scope="P1", line="FNO_repeat"),
        *(f"{p} " + status(primary, claim="C1.2", scope=p, line="joint_map_main") for p in PLATFORMS[1:]),
    ))
    methods = ("LR", "DPC")
    passed = v("gate.main.passing_comparisons")
    required = v("gate.main.required_comparisons")
    comparators = source_csv("e11_equal_deployments")
    missing = []
    for method in methods:
        _, absent = main_gate_rows(comparators, method)
        if absent:
            missing.append(f"{method}: {', '.join(absent)}")
    pooled_verdicts = ". ".join(f"{method} {v(f'gate.{method}.pooled_verdict')}" for method in methods)
    missing_comparators = f" Missing comparator rows ({'; '.join(missing)})." if missing else ""
    nonpassing = ", ".join(
        f"{row['platform']} {row['backbone']} {STATUS[row['status__truth']]}"
        for row in source_csv("e11_paired_redesign")
        if row["method"] == "DPC" and row["scope"] == "platform_backbone"
        and STATUS[row["status__truth"]] != "pass"
    )
    redesign_verdict = f"{v('pairs.DPC.passing_cells')} of {v('pairs.DPC.cells')} cells pass."
    if nonpassing:
        redesign_verdict += f" {nonpassing}."
    mixed = "main"
    primary_mitigation = one(primary, claim="C3.1", line=mixed)
    primary_mitigation_verdict = verdict(primary_mitigation)
    if primary_mitigation["scope"] != "P3+P4":
        primary_mitigation_verdict += f" ({primary_mitigation['scope']})"
    p_doubling = format_number(v("dose.double.p"), ".3f")
    kappa = "; ".join(
        f"{p} {status(fresh, claim='C2.2′b', platform=p, sigma='positive')}" for p in PLATFORMS
    )
    gate_verdict = status(fresh, claim="C2.3′", scope="ALL", method="LR")
    gate_endpoint = one(source_csv("e11_policy_endpoints"), scope="ALL", sigma="all", rule="rho_LR")
    gate_denominator = int(gate_endpoint["positive_sigma_clusters"])
    gate_bound = format_number(v("policy.rho_LR.all.harm_upper95"), ".2%")
    mitigation_verdict = v("policy.debiased_LR.all.reported_verdict")
    required_intervals = 2 * len(FIXED)
    return (
        ("Claim", "Description", "Observed verdict"),
        ("C1.1", "Response agreement at the queries predicts near-optimal control (BA ≥ .8). "
         "DPC also uses on-graph state-part error on P2–P4. " + mpc_description,
         f"DPC: {response}. MPC (FNO): {mpc_response}."),
        ("C1.2", "Directional contrast: repair only the action response versus repair only the on-graph prediction",
         mechanism + "."),
        ("C1.3", "Excitation, coverage and contamination drive response and outcome",
         f"Excitation: {excitation}. Coverage: {coverage}. Contamination: {contamination}."),
        ("C2.1", "Open-loop error is insensitive to the action response",
         f"P1: {status(primary, claim='C2.1', scope='P1', line=mixed)}; across tiers: {status(primary, claim='C2.1', scope='P1', line='stratified_minus_unstratified_e10')}."),
        ("C2.2", "The preregistered readout identifies harm better than practice checks",
         status(primary, claim="C2.2", scope="P3+P4", line=mixed, method="LR", main_reading="D0_risk")),
        ("C2.3", "Transfer of a frozen readout threshold",
         f"{status(primary, claim='C2.3', scope='P3+P4', line=mixed)} "
         f"({v('legacy.transfer.harmful')} of {v('legacy.transfer.clusters')} clusters had harmful deployments)"),
        ("C3.1", "LR deployed under the preregistered readout is safe and beats practice",
         primary_mitigation_verdict),
        ("C3.2", "Short excited episodes improve DPC dose-dependently; a 10% share beats doubling logs",
         f"Dose: {by_platform('C3.2','dose_main')}. Doubling: {status(primary, claim='C3.2', scope='P1+P2+P3+P4', line='pooled_budget')}, p={p_doubling}."),
        ("C2.2′a", f"The gate admits fewer harmful designs than ten matched checks per method. Each comparison requires at least "
         f"{v('setup.matching.minimum_non_tied_clusters')} non-tied clusters, one-sided p < {v('setup.one_sided_alpha'):g}, "
         f"and excess harms of at least {v('setup.matching.minimum_extra_harm_fraction'):.0%} of harmful designs in the comparator scope. The pooled method requires complete outcomes, "
         f"at least {v('setup.matching.minimum_harmful_models')} harmful models and "
         f"{v('setup.matching.minimum_safe_release_fraction'):.0%} safe release.",
         f"{pooled_verdicts}. Comparator checks {passed}/{required}.{missing_comparators}"),
        ("C2.2′b", f"On excited DPC, kappa at least {v('setup.kappa_lower'):g} predicts near-optimality. "
         f"Point BA is at least {v('setup.min_predictive_balanced_accuracy'):g} with complete observations and "
         f"{v('setup.min_prediction_class_count')} or more per class. Abstentions count as negative predictions.", kappa),
        ("C2.3′", f"LR under the gate has a one-sided upper harm bound at most {v('setup.max_harm_cluster_upper95'):.0%}. "
         f"Require no unknown harm outcomes, at least {v('setup.min_harmful_clusters_for_transfer_validity')} naturally harmful "
         f"excited clusters, and at least {v('setup.transfer_min_safe_release'):.0%} release of safe valid LR.",
         f"{gate_verdict}. {v('policy.rho_LR.all.harmful')} of {gate_denominator} harmful, "
         f"including {v('policy.rho_LR.all.routine_harmful')} routine harms in the numerator. "
         f"Upper bound {gate_bound}. "
         f"Safe release {v('policy.rho_LR.all.safe_valid_LR_released')}/"
         f"{v('policy.rho_LR.all.safe_valid_LR')}. "
         f"Naturally harmful excited clusters {v('policy.rho_LR.all.naturally_harmful_clusters')}. "
         f"Unknown outcomes {v('policy.rho_LR.all.unknown_harm_outcomes')}."),
        ("C3.1′", f"Cluster harm upper bound at most {v('setup.max_harm_cluster_upper95'):.0%}. Corrected LR deploys at least "
         f"{v('setup.min_debiased_deployment_fraction'):.0%} of excited candidate models. "
         f"Require zero unknown correction outcomes. Compare with always LR, always DPC and the incumbent "
         f"in both the full and excited cohorts. All {required_intervals} paired intervals "
         f"must be complete and below zero.",
         f"{mitigation_verdict}. Unknown corrected harm outcomes {v('policy.debiased_LR.all.unknown_harm_outcomes')}."
         + (f" Intervals reported {v('policy.loss_difference.interval_count')}/{required_intervals}."
            if v('policy.loss_difference.interval_count') != required_intervals else "")),
        ("C3.3′", f"Redesign improves DPC by PDE and family among eligible excited pairs. Complete finite pairs, "
         f"at least {v('setup.redesign_min_non_tied_pairs')} non-ties and one-sided sign p < {v('setup.one_sided_alpha'):g}.",
         f"{redesign_verdict} The smallest observed non-tie count is {v('pairs.DPC.minimum_observed_non_ties')}."),
    )


def escape_tex(value):
    replacements = {
        "&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
        "–": "--", "′": "'", "≥": r"\ensuremath{\geq}", "≤": r"\ensuremath{\leq}"
    }
    return "".join(replacements.get(char, char) for char in str(value))


def write(out):
    out.mkdir(parents=True, exist_ok=True)
    tables = manuscript_tables()
    recorded = numbers()
    for number, rows in tables.items():
        with (out / f"table_{number}.csv").open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(rows)
        ratios = {
            1: (.18, .47, .35),
            2: (.09, .27, .17, .31, .16),
            3: (.08, .08, .17, .18, .18, .16, .15),
            4: (.12, .42, .46),
            5: (.30, .40, .30),
            6: (.34, .16, .16, .15, .19),
            7: (.43, .44, .13),
        }[number]
        alignment = "@{}" + "".join(
            rf"p{{\dimexpr{width:.2f}\linewidth-2\tabcolsep\relax}}" for width in ratios
        ) + "@{}"
        environment = "longtable" if number == 4 else "tabular"
        lines = [
            r"\begingroup", r"\setlength{\tabcolsep}{3pt}",
            r"\par\noindent" if environment == "tabular" else r"\par",
            rf"\begin{{{environment}}}{{{alignment}}}", r"\hline",
        ]
        for index, row in enumerate(rows):
            lines.append(" & ".join(map(escape_tex, row)) + r" \\")
            if index == 0:
                lines.append(r"\hline")
                if environment == "longtable":
                    lines.append(r"\endhead")
        lines.extend((r"\hline", rf"\end{{{environment}}}"))
        if number == 3:
            alternate = recorded["table3.alternate_loss_limit"]["value"]
            registered = recorded["setup.near_excess_threshold"]["value"]
            kappa = recorded["setup.kappa_lower"]["value"]
            lines.extend((r"\par\smallskip\raggedright\noindent", escape_tex(
                f"Registered near-optimality means J/Jref - 1 <= {registered:g}. "
                f"The alternate normalized-loss cutoff is {alternate:g}. "
                f"Balanced accuracy uses kappa >= {kappa:g} on excited fresh-seed logs."
            )))
        lines.extend((r"\par", r"\endgroup"))
        (out / f"table_{number}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/paper/tables"))
    write(parser.parse_args().out)


if __name__ == "__main__":
    main()
