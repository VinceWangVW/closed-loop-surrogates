"""Regression checks for the archived manuscript inputs and generated tables."""

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "reproduce/paper.py"


def test_manuscript_tables_and_numbers(tmp_path):
    subprocess.run(
        [sys.executable, "-B", str(ENTRY), "--skip-figures", "--out", str(tmp_path)],
        cwd=ROOT,
        check=True,
    )
    receipt = json.loads((tmp_path / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["tables"] == 7
    assert receipt["paper_excerpt_checks"] == {"match": 441, "external context": 1}
    assert receipt["archived_output_differences"] == []
    assert (tmp_path / "consistency.md").read_bytes() == (ROOT / "paper/consistency.md").read_bytes()
    with (tmp_path / "paper_number_checks.csv").open(encoding="utf-8", newline="") as handle:
        checks = list(csv.DictReader(handle))
    assert len(checks) == 442
    assert all(row["status"] in {"match", "external context"} for row in checks)
    figure3, = (row for row in checks if row["key"] == "setup.fig3_marker_upper_clip")
    assert (figure3["paper_value"], figure3["computed"]) == ("Upper axis edge", "5.82")
    output_tables = tmp_path / "tables"
    assert len(list(output_tables.glob("table_*.tex"))) == 7
    assert r"\textasciicircum{}" in (output_tables / "table_2.tex").read_text()
    assert r"\begin{longtable}" in (output_tables / "table_4.tex").read_text()
    assert "Loss <= 0.1 count" in (output_tables / "table_3.csv").read_text()
    assert "alternate normalized-loss cutoff is 0.1" in (output_tables / "table_3.tex").read_text()
    assert "Safe release 431/540" in (output_tables / "table_4.csv").read_text()
    assert "Naturally harmful excited clusters 98" in (output_tables / "table_4.csv").read_text()
    assert "FNO MPC uses response agreement and on-graph state-part error" in (output_tables / "table_4.csv").read_text()
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert [numbers[f"table3.P{i}.alternate_count"]["value"] for i in range(1, 5)] == [69, 32, 66, 45]
    assert numbers["intervention.DPC.repair_response.unique_clusters"]["value"] == 41
    assert numbers["intervention.DPC.repair_response.near_registered_unique_clusters"]["value"] == 36
    assert numbers["fig5.same_initial_natural_dpc_relative_cost"]["value"] == pytest.approx(-.04758976)
    tex = (tmp_path / "numbers.tex").read_text(encoding="utf-8")
    assert r"\providecommand{\PaperNumber}[1]" in tex
    assert r"\detokenize{fresh.excited_clusters}\endcsname{240}" in tex
    assert r"\detokenize{theory.counterexample.plus.cost}\endcsname{269/36}" in tex


@pytest.mark.figures
def test_fresh_overlay_keeps_changed_figures(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    pytest.importorskip("pypdfium2")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    definition = importlib.util.spec_from_file_location("paper_replay_under_test", ENTRY)
    replay = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(replay)
    analysis = tmp_path / "analysis"
    for source, published in replay.analysis_source_names().items():
        dest = analysis / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "results" / published, dest)
    def edit_row(relative, selectors, updates):
        path = analysis / relative
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames
            rows = list(reader)
        target, = [row for row in rows if all(row[key] == value for key, value in selectors.items())]
        target.update(updates)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    for relative in ("e11/figures_data/kappa_by_platform.csv", "e11/kappa_prediction.csv"):
        edit_row(relative, {"platform": "P1", "sigma": "positive"},
                 {"balanced_accuracy__truth": "0.801"})
    edit_row("e11/policy_endpoints.csv", {"scope": "ALL", "sigma": "all", "rule": "rho_LR"}, {
        "harmful_clusters__truth": "7", "zero_sigma_harmful_clusters__truth": "6",
        "upper95_positive_sigma_denominator__truth": "0.0541",
    })
    edit_row("e11/policy_endpoints.csv", {"scope": "ALL", "sigma": "all", "rule": "debiased_LR"},
             {"unknown_harm_outcomes__truth": "1"})
    edit_row("e11/claim_status.csv", {"claim": "C2.3′", "scope": "ALL", "method": "LR"},
             {"status__truth": "未通过"})
    edit_row("e11/claim_status.csv", {"claim": "C2.2′a", "scope": "ALL", "method": "LR"},
             {"status__truth": "未通过"})
    edit_row("e11/claim_status.csv", {"claim": "C3.1′", "scope": "ALL", "method": "LR"},
             {"status__truth": "不能判定"})
    edit_row("e11/paired_redesign.csv", {"scope": "platform_backbone", "platform": "P2",
                                        "backbone": "DeepONet", "method": "DPC"},
             {"status__truth": "预注册检验通过"})
    command = [sys.executable, "-B", str(ENTRY), "--analysis-root", str(analysis)]
    archive = subprocess.run([*command, "--skip-figures", "--out", str(tmp_path / "strict")],
                             cwd=ROOT, check=False, capture_output=True, text=True)
    assert archive.returncode != 0
    assert "Unexpected manuscript output differences" in archive.stderr
    fresh = tmp_path / "fresh"
    subprocess.run([*command, "--allow-fresh-differences", "--out", str(fresh)], cwd=ROOT, check=True)
    receipt = json.loads((fresh / "receipt.json").read_text(encoding="utf-8"))
    assert "numbers.json" in receipt["archived_output_differences"]
    assert "numbers.tex" in receipt["archived_output_differences"]
    assert receipt["archived_figure_differences"] == ["kappa_ba"]
    assert len(receipt["figures"]) == 9
    assert (fresh / "figures/kappa_ba.pdf").is_file()

    with (fresh / "tables/table_4.csv").open(newline="", encoding="utf-8") as handle:
        verdicts = {row["Claim"]: row["Observed verdict"] for row in csv.DictReader(handle)}
    assert "fail. 7 of 240 harmful, including 6 routine harms" in verdicts["C2.3′"]
    assert "Upper bound 5.41%" in verdicts["C2.3′"]
    assert "LR fail. DPC pass. Comparator checks 20/20." == verdicts["C2.2′a"]
    assert "Unknown corrected harm outcomes 1" in verdicts["C3.1′"]
    assert verdicts["C3.3′"].startswith("12 of 12 cells pass.")
    assert "P2 DeepONet" not in verdicts["C3.3′"]
    assert "FNO MPC uses response agreement and on-graph state-part error" in (
        fresh / "tables/table_4.csv"
    ).read_text(encoding="utf-8")


def test_sparse_theory_scores_keep_registered_verdicts(tmp_path):
    from theory.verify import DATA
    from score_w2 import score
    from score_w3 import compare
    from score_w5 import read
    from w5_release import primary_w5, reference_comparability

    output = tmp_path / "scores"
    output.mkdir()
    observed = [row for row in read(DATA / "A.csv") if row["platform"] == "P1"]
    forecast = json.loads((DATA / "positive_price_forecast.json").read_bytes())
    baseline = {
        tuple(key.split("/")): value
        for key, value in json.loads((DATA / "baselines.json").read_bytes()).items()
    }
    scores = {
        "W2": score(observed, read(DATA / "B.csv"), [], []),
        "W5": primary_w5(forecast, [], {}, reference_comparability([], forecast["historical_reference_ratios"])),
        "learning_W3": compare([], read(DATA / "C.csv"), read(DATA / "cell_forecasts.csv"),
                               read(DATA / "paired_forecasts.csv"), baselines=baseline),
        "W6_log_interval": json.loads((DATA / "W6_reference.json").read_bytes()),
        "P1_certificate": json.loads((DATA / "certificate_reference.json").read_bytes()),
    }
    for name, value in scores.items():
        (output / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    dest = tmp_path / "paper"
    subprocess.run(
        [sys.executable, "-B", str(ENTRY), "--theory-score-root", str(output),
         "--allow-fresh-differences", "--skip-figures", "--out", str(dest)],
        cwd=ROOT, check=True,
    )
    with (dest / "tables/table_7.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["Verdict"] == "Inconclusive" for row in rows)
    assert "P4 unscored" in rows[3]["Fresh-seed result"]
    assert "higher than predicted" not in rows[3]["Fresh-seed result"]
    values = json.loads((dest / "numbers.json").read_bytes())
    assert values["theory.kappa.total"] == {"value": 0, "source": "theory-score-root/W5.json"}


def test_table3_incomplete_classes_and_practice_gate(tmp_path, monkeypatch):
    from paper import sources
    from paper.practice import practice_label
    from paper.tables import manuscript_tables

    released = ROOT / "results"
    fixture = tmp_path / "results"
    shutil.copytree(released, fixture)
    monkeypatch.setattr(sources, "RESULTS", fixture)
    monkeypatch.setattr(sources, "SOURCES", fixture / "paper_sources")

    units = "figures/E11/units.csv"
    measures = "figures/E11_1D_analysis/measures.csv"
    sources.records.cache_clear()

    def replace(relative, rows):
        with (fixture / relative).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    try:
        rows = list(sources.records(units))
        p1 = [row for row in rows if row["platform"] == "P1" and row["controller"] == "DPC"
              and float(row["sigma"]) > 0]
        missing = next(row for row in p1 if row["j__truth"] and row["truth_diverged__truth"] == "False"
                       and float(row["j__truth"]) - float(row["j_ref__truth"])
                       <= .1 * (float(row["j_old__truth"]) - float(row["j_ref__truth"])))
        missing.update({"j__truth": "", "ruler_b__truth": "", "j_ref__truth": ""})
        replace(units, rows)
        sources.records.cache_clear()
        partial = manuscript_tables()[3][1]
        assert partial[1:4] == ("1.28", "0.05", 54)
        assert partial[4] == partial[6] == "unavailable"

        conflicting = next(row for row in p1 if row is not missing)
        reference = conflicting["j_ref__truth"]
        conflicting["j_ref__truth"] = str(float(reference) + 1)
        replace(units, rows)
        sources.records.cache_clear()
        with pytest.raises(ValueError, match="Inconsistent reference costs for P1"):
            manuscript_tables()
        conflicting["j_ref__truth"] = reference

        # The frozen scorer treats unobserved endpoints as unavailable.
        for row in rows:
            if row["platform"] == "P1" and row["controller"] == "DPC" and float(row["sigma"]) > 0:
                row.update({"j__truth": "", "ruler_b__truth": ""})
        replace(units, rows)
        harms = {row["unit_id"]: row["harmful__truth"] for row in rows if row["controller"] == "LR"}
        reading_rows = list(sources.records(measures))
        for row in reading_rows:
            if row["controller"] == "LR":
                row["e1__free"] = {"True": "1", "False": "0"}.get(harms[row["unit_id"]], "")
        replace(measures, reading_rows)
        sources.records.cache_clear()

        tables = manuscript_tables()
        assert tables[3][1][4] == "unavailable"
        assert tables[3][1][6] == "unavailable"
        assert practice_label() == "Practice-check gate (e1)"
        assert any(row[0] == "Practice-check gate (e1)" for row in tables[6])
    finally:
        sources.records.cache_clear()


@pytest.mark.parametrize(("reading", "label", "short_label"), [
    ("ens_rollout", "Ensemble-disagreement gate", "ensemble gate"),
    ("ope_cross", "Cross-ensemble off-policy evaluation gate", "cross-ensemble OPE"),
])
def test_practice_labels_distinguish_ensemble_disagreement_from_ope(monkeypatch, reading, label, short_label):
    from paper import practice

    monkeypatch.setattr(practice, "practice_reading", lambda: reading)
    assert practice.practice_label() == label
    assert practice.practice_label(short=True) == short_label


@pytest.mark.parametrize(("unscored", "missed", "expected"), [
    ({"P4"}, set(), "Hit"),
    ({"P3", "P4"}, {"P1", "P2"}, "Miss"),
])
def test_fresh_w5_uses_frozen_verdict_with_partial_coverage(tmp_path, unscored, missed, expected):
    from theory.verify import DATA
    from score_w2 import indexed
    from score_w5 import read
    from w5_release import primary_w5, reference_comparability

    observed = read(DATA / "A.csv")
    measured = indexed(read(DATA / "step1.csv"), lambda row: row["unit_id"])
    forecast = json.loads((DATA / "positive_price_forecast.json").read_bytes())
    for row in observed:
        if row["controller"] != "DPC" or row["arm"] != "natural" or float(row["sigma"]) <= 0:
            continue
        if row["platform"] in unscored:
            row["ruler_b"] = ""
        elif row["platform"] in missed:
            measured[row["unit_id"]].update(
                eligible__free="True", kappa__free=".1" if row["ruler_b"] == "near_optimal" else ".8"
            )

    results = primary_w5(forecast, observed, measured,
                         reference_comparability(observed, forecast["historical_reference_ratios"]))
    assert results["positive_BA_4_platforms"]["met"] is (expected == "Hit")
    scores = tmp_path / "scores"
    scores.mkdir()
    for source, dest in (
        ("W2_reference.json", "W2.json"),
        ("W3_reference.json", "learning_W3.json"),
        ("W6_reference.json", "W6_log_interval.json"),
        ("certificate_reference.json", "P1_certificate.json"),
    ):
        shutil.copyfile(DATA / source, scores / dest)
    (scores / "W5.json").write_text(json.dumps(results), encoding="utf-8")

    out = tmp_path / "paper"
    subprocess.run([sys.executable, "-B", str(ENTRY), "--theory-score-root", str(scores),
                    "--allow-fresh-differences", "--skip-figures", "--out", str(out)], cwd=ROOT, check=True)
    with (out / "tables/table_7.csv").open(encoding="utf-8", newline="") as handle:
        result = list(csv.DictReader(handle))[3]
    assert "at least 3 of 4 platforms" in result["Sealed prediction"]
    assert all(f"{p} unscored" in result["Fresh-seed result"] for p in unscored)
    assert result["Verdict"] == expected


@pytest.mark.parametrize(("method", "interval_case", "expected"), [
    ("LR", "missing", "inconclusive"),
    ("LR", "partial", "inconclusive"),
    ("DPC", "nonnegative", "fail"),
])
def test_fresh_claim_checks_follow_available_comparator_and_interval_data(
    tmp_path, monkeypatch, method, interval_case, expected
):
    from paper import check, numbers, sources, tables

    fixture = tmp_path / "results"
    shutil.copytree(ROOT / "results", fixture)
    monkeypatch.setattr(sources, "RESULTS", fixture)
    monkeypatch.setattr(sources, "SOURCES", fixture / "paper_sources")

    def alter(name, change):
        path = fixture / f"paper_sources/{name}.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(change(rows))

    def drop_comparator(rows):
        return [row for row in rows if
                (row["scope"], row["method"], row["variant"], row["reading"]) != ("ALL", method, "main", "e1")]

    def change_intervals(rows):
        if interval_case == "missing":
            return rows[1:]
        if interval_case == "partial":
            rows[0]["paired_models__truth"] = "1"
            return rows
        rows[0]["high95__truth"] = "0.01"
        rows[0]["pass__truth"] = "False"
        return rows

    alter("e11_equal_deployments", drop_comparator)
    alter("e11_policy_loss_intervals", change_intervals)
    sources.records.cache_clear()
    try:
        output = tmp_path / "checks"
        numbers_file = output / "numbers.json"
        numbers.write(numbers_file, None)
        checked = {row["key"]: row for row in check.report(numbers_file, output)}
        matching = checked[f"gate.{method}.pooled_verdict"]
        mitigation = checked["policy.debiased_LR.all.reported_verdict"]
        assert (matching["computed"], matching["status"]) == ("inconclusive", "mismatch")
        assert (mitigation["computed"], mitigation["status"]) == (expected, "mismatch")
        verdicts = {name: verdict for name, _, verdict in tables.manuscript_tables()[4]}
        assert f"{method} inconclusive" in verdicts["C2.2′a"]
        assert f"{method}: e1" in verdicts["C2.2′a"]
        assert verdicts["C3.1′"].startswith(expected + ".")
    finally:
        sources.records.cache_clear()
