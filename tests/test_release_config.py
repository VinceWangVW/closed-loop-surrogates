"""Check the readable configuration views against their executable sources."""
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "path",
    sorted((CONFIGS / "platforms").glob("*.yaml")) + sorted((CONFIGS / "analysis").glob("*.yaml")),
    ids=lambda path: path.name,
)
def test_readable_config_matches_frozen_subset(path):
    view = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, record in view["frozen_sources"].items():
        original = ROOT / record["frozen"]
        assert sha256(original) == record["sha256"]
        settings = json.loads(original.read_bytes())
        keys = record["fields"]
        expected = settings if keys is None else {key: settings[key] for key in keys}
        assert view["parameters"][name] == expected
    if "tiers" in view:
        bands = view["parameters"]["sigma_" + view["platform"]]
        assert view["tiers"] == {
            "LOG0": 0., "LOG2": bands["sigma2"], "LOG3": bands["sigma3"],
            "LOG4": bands["sigma4"], "EP3": bands["sigma3"], "EP4": bands["sigma4"],
        }


def test_controller_recipe_and_readout_views():
    from pde_control.e10.controllers.dpc import DPCSpec
    from pde_control.e10.controllers.lr import design_lr
    from pde_control.e10.controllers.mpc import MPCSpec
    from pde_control.e10.platforms.positive import recipe_for
    from pde_control.e10x.measure import RECIPE

    expected = {
        "dpc": asdict(DPCSpec()),
        "mpc": asdict(MPCSpec()),
        "lr": {
            key: inspect.signature(design_lr).parameters[key].default
            for key in ("reference_count", "max_iterations", "chunk", "vectorize")
        },
        "readouts": RECIPE,
        "recipes": {
            platform: {name: asdict(recipe_for(platform, name, 1)) for name in ("deeponet", "fno", "unet")}
            for platform in ("P1", "P2", "P3", "P4")
        },
    }
    for name in ("controllers", "recipes", "readouts"):
        view = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
        for label, record in view["code_sources"].items():
            assert sha256(ROOT / record["path"]) == record["sha256"]
            assert view["parameters"][label] == expected[label]
