"""Recover the E11 practice-gate choice from the published unit exports."""

from .sources import optional_number, records, source_csv, truth


def practice_reading():
    from pde_control.e10.analysis.claims import MITIGATION_PRACTICAL
    from pde_control.e11.analysis.rules import OLD, choose_practice_rule

    units = records("figures/E11/units.csv")
    readings = {
        (row["unit_id"], row["controller"]): row
        for row in records("figures/E11_1D_analysis/measures.csv")
    }
    corrected = {
        row["unit_id"]: row["selected_controller__free"]
        for row in source_csv("e11_decisions")
        if row["rule"] == "debiased_LR"
    }
    candidates = []
    for row in units:
        if row["controller"] != "LR":
            continue
        unit = row["unit_id"]
        measured = readings.get((unit, "LR"), {})
        outcome = {
            field: optional_number(measured.get(f"{field}__free"))
            for field in MITIGATION_PRACTICAL
        }
        # E11 exports PE in measurement direction and ranks it in risk direction.
        if outcome["PE"] is not None:
            outcome["PE"] = -outcome["PE"]
        outcome.update(
            {field: row[field] for field in ("unit_id", "platform", "backbone", "tier", "cluster_id")},
            design_attempted=truth(row["design_attempted__free"]),
            design_failed={"True": True, "False": False}.get(row["design_failed__free"]),
            harmful={"True": True, "False": False}.get(row["harmful__truth"]),
        )
        candidates.append({
            "has_lr": True,
            "sigma": float(row["sigma"]),
            "outcomes": {"LR": outcome},
            "decisions": {"debiased_LR": corrected.get(unit) or OLD},
        })
    return choose_practice_rule(candidates)["reading"]


def practice_label(*, short=False):
    reading = practice_reading()
    # The ensemble availability filter also includes cross-ensemble OPE, which measures cost.
    if reading in ("ens_log", "ens_rollout"):
        return "ensemble gate" if short else "Ensemble-disagreement gate"
    if reading == "ope_cross":
        return "cross-ensemble OPE" if short else "Cross-ensemble off-policy evaluation gate"
    if reading == "ope_design":
        return "design OPE gate" if short else "Design-surrogate off-policy evaluation gate"
    if reading is None:
        return "practice gate (unscored)" if short else "Practice-check gate (unscored)"
    return f"{reading} gate" if short else f"Practice-check gate ({reading})"
