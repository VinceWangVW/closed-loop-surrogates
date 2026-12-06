"""E5 shared model recipes, observed-only fitting, and model receipts."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from pde_control import models as legacy

from pde_control.linear_models import LeastSquaresModel
from pde_control.records import file_hash, read_json

class Spectral32(legacy.Spectral1d):
    """The registered width-only FNO cost reduction."""

    def __init__(self):
        nn.Module.__init__(self)
        width = 32
        shape = (width, width, legacy.FNO_MODES, 2)
        self.weight_parts = nn.Parameter(torch.empty(shape, dtype=legacy.DTYPE))
        nn.init.uniform_(self.weight_parts, 0.0, 1 / width**2)

class FNO32(legacy.FNO):
    def __init__(self, S, scale):
        legacy.ResidualModel.__init__(self, S, scale)
        width = 32
        self.lift = nn.Linear(legacy.NA + 2, width, dtype=legacy.DTYPE)
        self.spectral = nn.ModuleList(Spectral32() for _ in range(legacy.FNO_LAYERS))
        self.local = nn.ModuleList(
            nn.Conv1d(width, width, 1, dtype=legacy.DTYPE) for _ in range(legacy.FNO_LAYERS)
        )
        self.project_in = nn.Linear(width, 128, dtype=legacy.DTYPE)
        self.project_out = nn.Linear(128, 1, dtype=legacy.DTYPE)
        grid = torch.arange(1, legacy.N + 1, dtype=legacy.DTYPE).reshape(1, legacy.N, 1)
        self.register_buffer("x", grid / (legacy.N + 1))

def _small_fno(S, scale, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return FNO32(S, scale)

def _restore_model(state):
    if state["status"] != "complete":
        raise ValueError("Only complete model weights are eligible")
    config, weights = state["config"], state["weights"]
    scale = legacy.Scale(**state["scale"])
    if config["architecture"] == "LS0":
        return LeastSquaresModel(weights["weights_normalized"], weights["S"], scale).eval()
    if config["architecture"] == "fno" and config["width"] == 32:
        model = _small_fno(weights["S"], scale, config["seed"])
    elif config["architecture"] == "V-aff0-dev":
        from pde_control.e3.l3.models import build_model

        model = build_model(weights["S"], scale, structure="V-aff0-dev",
                            init_seed=config["seed"], deviation=state["deviation"])
    else:
        return legacy._restore(state)
    model.load_state_dict(weights)
    return model.freeze()

def load_model(path):
    """Load an immutable, complete formal E5 model and verify its receipt."""
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt"
    receipt = read_json(path.with_name("training.json"))
    if (receipt["status"] != "complete" or receipt["pilot"]
            or receipt["model_sha256"] != file_hash(path)):
        raise ValueError("A completed formal E5 model bound to its receipt is required")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["config"].get("smoke"):
        raise ValueError("A reduced model is ineligible for formal measurement")
    return _restore_model(state)
