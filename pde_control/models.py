"""v13 residual surrogate architectures and deterministic fixed-budget training."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import json

import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DTYPE = torch.float64
N = 64
NA = 3
FNO_MODES = 16
FNO_WIDTH = 64
FNO_LAYERS = 4
FNO_PADDING = 8

@dataclass(frozen=True)
class Scale:
    u: float
    a: float
    delta: float

def array64(value):
    return torch.as_tensor(value, dtype=DTYPE, device="cpu")

def _mlp(n_in, width):
    layers = [
        nn.Linear(n_in, width, dtype=DTYPE),
        nn.Tanh(),
        nn.Linear(width, width, dtype=DTYPE),
        nn.Tanh(),
        nn.Linear(width, N, dtype=DTYPE),
    ]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)

class ResidualModel(nn.Module):
    """Operate on normalized grid inputs internally and modal vectors externally."""

    def __init__(self, S, scale):
        super().__init__()
        self.register_buffer("S", array64(S).clone())
        self.scale = scale

    def grid_input(self, q, a):
        return torch.cat((q @ self.S.T / self.scale.u, a / self.scale.a), dim=-1)

    def forward(self, q, a):
        # S is orthogonal and symmetric. Apply the identity residual exactly.
        return q + self.scale.delta * (self.grid_increment(self.grid_input(q, a)) @ self.S)

    def freeze(self):
        self.eval().requires_grad_(False)
        return self

class DeepONet(ResidualModel):
    def __init__(self, S, scale, width=128):
        super().__init__(S, scale)
        self.branch = _mlp(N + NA, width)
        self.trunk = _mlp(1, width)
        self.b0 = nn.Parameter(torch.zeros((), dtype=DTYPE))
        self.register_buffer("x", torch.arange(1, N + 1, dtype=DTYPE).reshape(-1, 1) / (N + 1))
        self.register_buffer("_modal_trunk", None, persistent=False)
        self.register_buffer("_modal_bias", None, persistent=False)

    def grid_increment(self, inputs):
        return self.branch(inputs) @ self.trunk(self.x).T + self.b0

    @torch.no_grad()
    def freeze(self):
        super().freeze()
        self._modal_trunk = self.trunk(self.x).T @ self.S
        self._modal_bias = self.b0 * self.S.sum(dim=0)
        return self

    def train(self, mode=True):
        if mode:
            self._modal_trunk = self._modal_bias = None
        return super().train(mode)

    def forward(self, q, a):
        if self._modal_trunk is None:
            return super().forward(q, a)
        increment = self.branch(self.grid_input(q, a)) @ self._modal_trunk + self._modal_bias
        return q + self.scale.delta * increment

class LinearTwin(ResidualModel):
    def __init__(self, S, scale, whitening=None):
        super().__init__(S, scale)
        self.affine = nn.Linear(N + NA, N, dtype=DTYPE)
        nn.init.normal_(self.affine.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.affine.bias)
        if whitening is None:
            self.register_buffer("whitening_mean", None)
            self.register_buffer("whitening_matrix", None)
        else:
            mean, matrix = whitening
            self.register_buffer("whitening_mean", array64(mean).clone())
            self.register_buffer("whitening_matrix", array64(matrix).clone())

    def grid_increment(self, inputs):
        if self.whitening_matrix is not None:
            inputs = (inputs - self.whitening_mean) @ self.whitening_matrix
        return self.affine(inputs)

class Spectral1d(nn.Module):
    """Dense one-dimensional low-frequency spectral convolution."""

    def __init__(self):
        super().__init__()
        shape = (FNO_WIDTH, FNO_WIDTH, FNO_MODES, 2)
        self.weight_parts = nn.Parameter(torch.empty(shape, dtype=DTYPE))
        nn.init.uniform_(self.weight_parts, 0.0, 1 / FNO_WIDTH**2)

    def forward(self, values):
        length = values.shape[-1]
        signal = torch.fft.rfft(values, dim=-1)
        weight = torch.view_as_complex(self.weight_parts)
        low = torch.einsum("bim,iom->bom", signal[..., :FNO_MODES], weight)
        # Supply the original (padded) real signal length explicitly.
        return torch.fft.irfft(low, n=length, dim=-1)

class FNO(ResidualModel):
    def __init__(self, S, scale):
        super().__init__(S, scale)
        self.lift = nn.Linear(NA + 2, FNO_WIDTH, dtype=DTYPE)
        self.spectral = nn.ModuleList(Spectral1d() for _ in range(FNO_LAYERS))
        self.local = nn.ModuleList(
            nn.Conv1d(FNO_WIDTH, FNO_WIDTH, 1, dtype=DTYPE) for _ in range(FNO_LAYERS)
        )
        self.project_in = nn.Linear(FNO_WIDTH, 128, dtype=DTYPE)
        self.project_out = nn.Linear(128, 1, dtype=DTYPE)
        self.register_buffer("x", torch.arange(1, N + 1, dtype=DTYPE).reshape(1, N, 1) / (N + 1))

    def grid_increment(self, inputs):
        state = inputs[:, :N].unsqueeze(-1)
        actions = inputs[:, None, N:].expand(-1, N, -1)
        grid = self.x.expand(len(inputs), -1, -1)
        values = self.lift(torch.cat((state, actions, grid), dim=-1)).transpose(1, 2)
        values = F.pad(values, (0, FNO_PADDING))
        for index, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            values = spectral(values) + local(values)
            if index < FNO_LAYERS - 1:
                values = F.gelu(values)
        values = values[..., :N].transpose(1, 2)
        return self.project_out(F.gelu(self.project_in(values))).squeeze(-1)

def _build_model(S, scale, config, whitening=None):
    # Reconstructing a saved module does not advance any caller's RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        if config["architecture"] == "deeponet":
            return DeepONet(S, scale, config["width"])
        if config["architecture"] in {"twin", "twin_whitened"}:
            return LinearTwin(S, scale, whitening)
        if config["architecture"] == "fno":
            return FNO(S, scale)
    raise ValueError(f"unknown architecture: {config['architecture']}")

def _digest_data(*arrays):
    digest = sha256()
    for value in arrays:
        array = np.ascontiguousarray(value, dtype=np.float64)
        digest.update(str(array.shape).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()

def learning_rate(epoch, epochs):
    """Epoch is zero-based, so the first lower LR follows the stated fraction."""
    halvings = sum(epoch >= round(fraction * epochs) for fraction in (0.5, 0.75, 0.9))
    return 1e-3 * 0.5**halvings

class NonfiniteTraining(RuntimeError):
    """A fixed-budget arm whose optimizer or loss became non-finite."""

def _atomic_save(path, data, *, json_text=False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w" if json_text else "wb") as output:
        if json_text:
            json.dump(data, output, indent=2, allow_nan=False)
            output.write("\n")
        else:
            torch.save(data, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)

def _restore(state):
    if state["status"] == "nonfinite":
        raise NonfiniteTraining("saved training arm has a non-finite failure")
    if state["status"] != "complete":
        raise ValueError("only final training weights are eligible")
    weights = state["weights"]
    whitening = None
    if state["config"]["architecture"] == "twin_whitened":
        whitening = weights["whitening_mean"], weights["whitening_matrix"]
    model = _build_model(weights["S"], Scale(**state["scale"]), state["config"], whitening)
    model.load_state_dict(weights)
    return model.freeze()
