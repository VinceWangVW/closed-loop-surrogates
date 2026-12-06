"""Reader-facing evidence tables and expectation scorecard for A-prime."""

from collections import Counter

from pde_control.e10.analysis.claims import FAIL, PASS, PRACTICAL, UNKNOWN

MEASURES = (*PRACTICAL, "D0", "L_cons", "ens_act", "rho", "kappa")
COORDINATES = ("unit_id", "cluster_id", "platform", "backbone", "tier", "sigma")
ENDPOINT_FIELDS = ("loss_public", "harmful", "ruler_a", "ruler_b", "j", "j_old", "j_ref",
                   "loss_public_unprotected", "ruler_b_unprotected", "truth_diverged",
                   "lr_method_partition", "lr_method_relative_excess", "same_data_ls_action_error")


def unit_and_reading_exports(measured, redesigned):
    units, readings, decisions = [], [], []
    for unit in measured:
        coords = {key: unit[key] for key in COORDINATES}
        for name, outcome in unit["outcomes"].items():
            keys = {**coords, "controller": name}
            units.append({**keys, "design_attempted__free": outcome["design_attempted"],
                          "design_failed__free": outcome["design_failed"],
                          **{key + "__truth": outcome.get(key) for key in ENDPOINT_FIELDS}})
            row = {**keys, "eligible__free": unit["eligible"], "abstention_reason__free": unit.get("abstention_reason"),
                   "c__truth": unit.get("c", outcome.get("c")), "state_error__truth": unit.get("state_error", outcome.get("state_error")),
                   "corrected_c__truth": unit["corrected_c"]}
            for reading in MEASURES:
                # E10 risk normalization negates PE for ranking. Reader export
                # keeps the observed reading with its original direction.
                raw = outcome.get(reading)
                row[reading + "__free"] = -raw if reading == "PE" and raw is not None else raw
                row[reading + "_status__free"] = outcome.get(reading + "_status")
            readings.append(row)
    for unit in redesigned:
        for name, selection in unit["decisions"].items():
            information = "truth" if name == "practical_protection" else "free"
            decisions.append({**{field: unit[field] for field in COORDINATES}, "rule": name,
                              "information": information,
                              "selected_controller__free": selection if information == "free" else None,
                              "selected_controller__truth": selection if information == "truth" else None})
    return units, readings, decisions


def count_threshold(status, minimum):
    states = Counter(status)
    if states[PASS] >= minimum:
        return True
    if states[PASS] + states[UNKNOWN] < minimum:
        return False
    return None


def scorecard(tables):
    status = tables["claim_status.csv"]
    def match(name, *, scope="ALL", method=None, contrary=False):
        row, = (r for r in status if r["claim"] == name and r["scope"] == scope
                and (method is None or r["method"] == method))
        state = row["status__truth"]
        return None if state == UNKNOWN else state == (FAIL if contrary else PASS)

    def count(name, n):
        return count_threshold([r["status__truth"] for r in status if r["claim"] == name], n)

    rule_rows = [r for r in tables["policy_endpoints.csv"] if r["rule"] in ("rho_LR", "debiased_LR") and r["sigma"] == "all"]
    severe = [r for r in rule_rows if r["scope"] != "ALL" and r["harmful_clusters__truth"] > 0]
    localized = None if any(r["unknown_harm_outcomes__truth"] for r in rule_rows) else bool(severe and all(r["scope"] == "P2" for r in severe))
    estimates = sum(r["estimated_accurately__truth"] for r in tables["response_estimates.csv"] if r["backbone"] == "ALL")
    matrix = [
        ("Q1", .85, "C2.2′a 的 LR 通过", match("C2.2′a", method="LR")),
        ("Q2", .80, "C2.2′a 的 DPC 通过", match("C2.2′a", method="DPC")),
        ("Q3", .90, "C2.2′b 至少三个平台通过", count("C2.2′b", 3)),
        ("Q4", .05, "P2 的 C2.2′b 通过", match("C2.2′b", scope="P2")),
        ("Q5", .90, "C2.3′ 通过", match("C2.3′")),
        ("Q6", .80, "C3.1′ 通过", match("C3.1′")),
        ("Q7", .85, "C3.3′ 不少于十格通过", count("C3.3′", 10)),
        ("Q8", .75, "C3.3′ 的 P2 DeepONet 格未通过", match("C3.3′", scope="P2/DeepONet", contrary=True)),
        ("Q8b", .55, "两条规则至少出现一项有害部署，且有害全部在 P2", localized),
        ("Q9", .80, "至少十五个平台×档达到估计精度线", estimates >= 15),
    ]
    return [{"expectation": key, "prediction": proposition, "probability": p, "event__truth": event,
             "status__truth": "不能判定" if event is None else "命中" if event else "未命中",
             "brier_loss__truth": None if event is None else (p - event)**2}
            for key, p, proposition, event in matrix]


FIGURES = {
    "response_accuracy_by_tier.csv": "response_estimates.csv",
    "cross_tier_matching.csv": "equal_deployments.csv",
    "kappa_by_platform.csv": "kappa_prediction.csv",
    "rho_auc_within_tier.csv": "rho_auc_gaps.csv",
    "paired_redesign_cells.csv": "paired_redesign.csv",
    "rule_risk_and_loss.csv": "policy_endpoints.csv",
}
