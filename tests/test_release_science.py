import ast
import csv
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from pde_control.e10.platforms import make_platform
from pde_control.records import digest
from pde_control.release.runtime import E11Ledger, METHODS
from pde_control.release.seeds import e10_seed, e11_seed

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("cohort,derive", [("e10", e10_seed), ("e11", e11_seed)])
def test_published_production_data_seeds(cohort, derive):
    prefix = "e10/production/" if cohort == "e10" else "e11/oned/production/"
    domain = 44 if cohort == "e10" else 48
    with (ROOT / "configs" / "seeds" / f"{cohort}_units.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    data = [row for row in rows if row["evidence"] == "dataset bundle" and row["stream"] in {"train", "validation"}]
    assert len(data) == (384 if cohort == "e10" else 576)
    assert len({int(row["seed"]) for row in data}) == len(data)
    for row in data:
        seed = int(row["seed"])
        assert row["unit_id"].startswith(prefix)
        assert seed >> 56 == domain
        assert derive(row["unit_id"], row["stream"]) == seed


@pytest.mark.parametrize("platform", ["P3", "P4"])
def test_periodic_platform_constant_equilibrium(platform):
    plant = make_platform(platform)
    q = np.full((2, len(plant.Q)), 0.375)
    a = np.zeros((len(q), len(plant.R)))
    np.testing.assert_allclose(plant.true_step(q, a), q, rtol=0, atol=1e-12)


def test_constant_response_from_observed_closed_loop_logs():
    from pde_control.e11.oned.science import estimate_response

    rng = np.random.default_rng(84703)
    q = rng.normal(size=(200, 8))
    r = rng.normal(size=(200, 2))
    # Choose logged variations orthogonal to fitted state features.
    r -= q @ np.linalg.lstsq(q, r, rcond=None)[0]
    old = rng.normal(size=(2, 8))
    exact_response = rng.normal(size=(8, 2))
    a = q @ old.T + r
    y = 0.9 * q + r @ exact_response.T
    estimates, draws = estimate_response(lambda q, a: 0.9 * q, q, a, y,
                                         platform="P1", n_paths=20, steps=10)
    assert estimates["response_failure"] is None
    np.testing.assert_allclose(estimates["estimated_old_gain"], old, rtol=0, atol=1.e-12)
    np.testing.assert_allclose(estimates["G"], exact_response, rtol=0, atol=1.e-10)
    assert draws.shape == (200, 8, 2)


def test_local_journal_refuses_out_of_order_uncommitted_reads(tmp_path):
    journal = E11Ledger(tmp_path / "unit.sqlite", {"identity": {"unit_id": "e11/demo"}, "release": "smoke"})
    with pytest.raises(ValueError, match="requires"):
        journal.record("reading", {"rho": 1.1}, "DPC")
    journal.record("fit", {"information": "free"})
    journal.record("estimate", {"information": "free"})
    for method in ("LR", "DPC"):
        journal.record("natural_design", {"gain": None}, method)
    journal.record("identify", {"information": "free"})
    for method in ("corrected_LR", "corrected_DPC"):
        journal.record("corrected_design", {"gain": None}, method)
    journal.record("free_model", {"information": "free"})
    value = {"rho": 1.1}
    journal.record("decision", {"controller_reading_sha256": {m: digest(value) for m in METHODS}})
    with pytest.raises(ValueError, match="differs"):
        journal.record("reading", {"rho": 1.2}, "DPC")
    first = journal.record("reading", value, "DPC")
    assert journal.record("reading", value, "DPC") == first
    with pytest.raises(ValueError, match="requires"):
        journal.record("outcome", {"information": "truth"}, "DPC")


def test_projected_scientific_source_spans_and_imports():
    packet = json.loads((ROOT / "docs/science_source_manifest.json").read_text(encoding="utf-8"))
    for relative, item in packet["modules"].items():
        path = ROOT / relative
        text = path.read_text(encoding="utf-8")
        module = ast.parse(text)
        lines = text.splitlines(keepends=True)
        names = {node.name: node for node in module.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for name, node in tuple(names.items()):
            if isinstance(node, ast.ClassDef):
                names.update({f"{name}.{m.name}": m for m in node.body if isinstance(m, ast.FunctionDef)})
        for row in item["symbols"]:
            node = names[row["symbol"]]
            first = min(node.lineno, *(m.lineno for m in node.decorator_list)) if node.decorator_list else node.lineno
            assert hashlib.sha256("".join(lines[first-1:node.end_lineno]).encode()).hexdigest() == row["sha256"]
        module_path = relative.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        loaded = importlib.import_module(module_path)
        assert Path(loaded.__file__).resolve() == path.resolve()
