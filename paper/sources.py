"""Paths and readers for the manuscript's presentation inputs."""

import csv
from functools import cache
import json
import os
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("PDE_PAPER_RESULTS", ROOT / "results"))
SOURCES = RESULTS / "paper_sources"
FIGURES = RESULTS / "figures"
PLATFORMS = ("P1", "P2", "P3", "P4")


@cache
def records(path):
    with (RESULTS / path).open(encoding="utf-8", newline="") as handle:
        return tuple(csv.DictReader(handle))


def source_csv(name):
    return records(f"paper_sources/{name}.csv")


def source_json(name):
    return json.loads((SOURCES / f"{name}.json").read_text(encoding="utf-8"))


def theory_score(name, archived, *, optional=False):
    """Read a scoring output when a theory replay is supplied."""
    root = os.environ.get("PDE_PAPER_THEORY_SCORES")
    if root:
        path = Path(root) / f"{name}.json"
        if not optional or path.is_file():
            return json.loads(path.read_bytes())
    return archived()


def theory_source(name, archived):
    return f"theory-score-root/{name}.json" if os.environ.get("PDE_PAPER_THEORY_SCORES") else archived


def w2_predictions():
    w2 = theory_score("W2", lambda: source_json("e11_theory_price_diagnostics"))
    response = w2["1_response_dominance"].get("ALL", {}).get("response", {})
    ope = w2["4_ope"].get("DPC", {})
    wrong = ope.get("dominance", {}).get("ALL", {}).get("response", {})
    flipped = ope.get("fixed_gain_replacement", {}).get("ALL", {}).get("strict_accept_to_reject", {})
    anchor = w2["5_residual"]
    return {
        "response": (response.get("met", 0), response.get("n", 0), response.get("primary_majority")),
        "wrong_ope": (wrong.get("met", 0), wrong.get("n", 0), wrong.get("primary_majority")),
        "true_response_reject": (flipped.get("met", 0), flipped.get("n", 0), flipped.get("primary_majority")),
        "redesigned_anchor": (anchor["anchor_hits"], anchor["anchor_hazard_defined"], anchor["anchor_primary"]),
    }


def main_gate_rows(readouts, method):
    from pde_control.e10.analysis.claims import PRACTICAL

    rows = [row for row in readouts
            if row["scope"] == "ALL" and row["method"] == method and row["variant"] == "main"]
    observed = {row["reading"] for row in rows}
    if len(observed) != len(rows) or observed.difference(PRACTICAL):
        raise ValueError(f"Invalid registered comparator roster for {method}")
    return rows, sorted(set(PRACTICAL).difference(observed))


def mitigation_verdict(rho, corrected, intervals):
    """Replay the frozen full-cohort verdict using the exported evidence."""
    from pde_control.e11.analysis.rules import FIXED, safety_claim

    required = {(band, comparator) for band in ("all", "positive") for comparator in FIXED}
    present = {(row["sigma"], row["comparator"]) for row in intervals}
    if present != required or len(intervals) != len(required):
        return "inconclusive"

    normalized = []
    for row in intervals:
        registered = optional_number(row["registered_models"], int)
        paired = optional_number(row["paired_models__truth"], int)
        high = optional_number(row["high95__truth"])
        if not registered or paired != registered or high is None:
            return "inconclusive"
        normalized.append({
            "comparator": row["comparator"], "registered_models": registered,
            "paired_models__truth": paired, "pass__truth": high < 0,
        })

    summaries = {}
    for name, row in (("rho_LR", rho), ("debiased_LR", corrected)):
        summaries[name] = {
            key: optional_number(row[key])
            for key in (
                "upper95_positive_sigma_denominator__truth", "positive_sigma_safe_release_fraction__truth",
                "positive_sigma_deployment_fraction",
            )
        }
        for key in ("positive_sigma_potential_harmful_clusters__truth", "unknown_harm_outcomes__truth"):
            value = optional_number(row[key], int)
            if value is None:
                return "inconclusive"
            summaries[name][key] = value
    return STATUS[safety_claim(summaries, normalized)["C3.1′"]]


def optional_number(value, cast=float):
    if value is None or value == "":
        return None
    number = cast(value)
    return number if isfinite(number) else None


def truth(value):
    return value == "True"


def one(rows, **where):
    matched = [row for row in rows if all(row[key] == value for key, value in where.items())]
    if len(matched) != 1:
        raise ValueError(f"Expected one row for {where!r}, got {len(matched)}")
    return matched[0]


STATUS = {"预注册检验通过": "pass", "未通过": "fail", "不能判定": "inconclusive", "描述": "descriptive"}
