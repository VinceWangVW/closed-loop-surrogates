import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paired_identity(tmp_path, monkeypatch):
    module = load(ROOT / "theory/identity.py")
    monkeypatch.setattr(module, "HERE", tmp_path)
    with module.np.load(ROOT / "theory/data/p1_physical.npz", allow_pickle=False) as data:
        result = module.full_linear(data)
    assert result["draws"] == 1024
    assert result["pass"]


def test_counterexample_exact_rationals():
    module = load(ROOT / "theory/counterexample.py")
    actual = module.r2()
    assert [actual[key]["total"] for key in ("1", "-1")] == ["269/36", "1973/324"]
