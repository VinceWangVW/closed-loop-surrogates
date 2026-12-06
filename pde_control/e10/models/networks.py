"""Residual surrogates in physical state and action coordinates."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pde_control import models as historical

@dataclass(frozen=True)
class Recipe:
    architecture: str
    epochs: int = 500
    batch_size: int = 256
    width: int | None = None
    dtype: str = "float64"
    schedule_rows: int | None = None

    def __post_init__(self):
        if self.architecture not in ("deeponet", "fno", "unet"):
            raise ValueError("Unknown surrogate architecture")
        if self.epochs < 1 or self.batch_size < 1 or self.dtype not in ("float64", "float32"):
            raise ValueError("Invalid training settings")
        if self.width is not None and self.width < 1:
            raise ValueError("Model width must be positive")
        if self.schedule_rows is not None and (type(self.schedule_rows) is not int or self.schedule_rows < 1):
            raise ValueError("The update schedule needs a positive reference transition count")

    def same_updates_as(self, reference_rows):
        """Keep the baseline optimizer update count and the learning-rate path."""
        return replace(self, schedule_rows=reference_rows)

class Residual(nn.Module):
    def __init__(self, transform, scales):
        super().__init__()
        self.register_buffer("S", transform.clone())
        self.register_buffer("scales", scales.clone())

    def forward(self, q, a=None, *, normalized=False):
        if normalized:
            return self.grid_increment(q)
        u, action, increment = self.scales.unbind()
        inputs = torch.cat((q @ self.S.T / u, a / action), dim=-1)
        return q + increment * (self.grid_increment(inputs) @ self.S)

def _mlp(n_in, width, n_out, dtype):
    layers = [
        nn.Linear(n_in, width, dtype=dtype), nn.Tanh(),
        nn.Linear(width, width, dtype=dtype), nn.Tanh(),
        nn.Linear(width, n_out, dtype=dtype),
    ]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)

class DeepONet(Residual):
    def __init__(self, transform, scales, actions, coordinates, width):
        super().__init__(transform, scales)
        states = len(transform)
        dtype = transform.dtype
        self.branch = _mlp(states + actions, width, states, dtype)
        self.trunk = _mlp(1, width, states, dtype)
        self.b0 = nn.Parameter(torch.zeros((), dtype=dtype))
        self.register_buffer("x", coordinates.reshape(states, 1))
        self.register_buffer("_modal_trunk", None, persistent=False)
        self.register_buffer("_modal_bias", None, persistent=False)

    def grid_increment(self, values):
        return self.branch(values) @ self.trunk(self.x).T + self.b0

    @torch.no_grad()
    def freeze(self):
        self.eval().requires_grad_(False)
        self._modal_trunk = self.trunk(self.x).T @ self.S
        self._modal_bias = self.b0 * self.S.sum(dim=0)
        return self

    def forward(self, q, a=None, *, normalized=False):
        if normalized or self._modal_trunk is None:
            return super().forward(q, a, normalized=normalized)
        u, action, increment = self.scales.unbind()
        values = torch.cat((q @ self.S.T / u, a / action), dim=-1)
        return q + increment * (self.branch(values) @ self._modal_trunk + self._modal_bias)

class Spectral1d(historical.Spectral1d):
    def __init__(self, width, modes, dtype):
        nn.Module.__init__(self)
        self.modes = modes
        self.weight_parts = nn.Parameter(torch.empty((width, width, modes, 2), dtype=dtype))
        nn.init.uniform_(self.weight_parts, 0.0, 1 / width**2)

    def forward(self, values):
        signal = torch.fft.rfft(values, dim=-1)[..., :self.modes]
        weight = torch.view_as_complex(self.weight_parts)
        transformed = torch.einsum("bim,iom->bom", signal, weight)
        return torch.fft.irfft(transformed, n=values.shape[-1], dim=-1)

class FNO(Residual):
    def __init__(self, transform, scales, actions, coordinates, width):
        super().__init__(transform, scales)
        self.states = len(transform)
        self.padding = historical.FNO_PADDING
        dtype = transform.dtype
        modes = min(historical.FNO_MODES, (self.states + self.padding) // 2 + 1)
        self.lift = nn.Linear(actions + 2, width, dtype=dtype)
        self.spectral = nn.ModuleList(Spectral1d(width, modes, dtype) for _ in range(historical.FNO_LAYERS))
        self.local = nn.ModuleList(
            nn.Conv1d(width, width, 1, dtype=dtype) for _ in range(historical.FNO_LAYERS)
        )
        self.project_in = nn.Linear(width, 128, dtype=dtype)
        self.project_out = nn.Linear(128, 1, dtype=dtype)
        self.register_buffer("x", coordinates.reshape(1, self.states, 1))

    def grid_increment(self, inputs):
        shape = inputs.shape[:-1]
        flat = inputs.flatten(0, -2) if inputs.ndim > 1 else inputs.unsqueeze(0)
        state = flat[:, :self.states, None]
        actions = flat[:, None, self.states:].expand(-1, self.states, -1)
        grid = self.x.expand(len(flat), -1, -1)
        values = self.lift(torch.cat((state, actions, grid), dim=-1)).transpose(1, 2)
        values = F.pad(values, (0, self.padding))
        for index, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            values = spectral(values) + local(values)
            if index < len(self.spectral) - 1:
                values = F.gelu(values)
        values = values[..., :self.states].transpose(1, 2)
        output = self.project_out(F.gelu(self.project_in(values))).squeeze(-1)
        return output.reshape(*shape, self.states)

class ConvBlock(nn.Module):
    def __init__(self, input_channels, output_channels, dtype, padding_mode):
        super().__init__()
        self.first = nn.Conv1d(input_channels, output_channels, 3, padding=1,
                               padding_mode=padding_mode, dtype=dtype)
        self.second = nn.Conv1d(output_channels, output_channels, 3, padding=1,
                                padding_mode=padding_mode, dtype=dtype)
        self.skip = (nn.Identity() if input_channels == output_channels
                     else nn.Conv1d(input_channels, output_channels, 1, dtype=dtype))

    def forward(self, x):
        return F.gelu(self.second(F.gelu(self.first(x))) + self.skip(x))

class UNet(Residual):
    """One-dimensional residual U-Net with two down/up levels and local skips."""

    def __init__(self, transform, scales, actions, coordinates, width, periodic):
        super().__init__(transform, scales)
        self.states = len(transform)
        if self.states < 8:
            raise ValueError("U-Net requires at least eight spatial points")
        dtype = transform.dtype
        padding = "circular" if periodic else "zeros"
        self.register_buffer("x", coordinates.reshape(1, 1, self.states))
        self.encode_full = ConvBlock(actions + 2, width, dtype, padding)
        self.encode_half = ConvBlock(width, 2 * width, dtype, padding)
        self.bottleneck = ConvBlock(2 * width, 4 * width, dtype, padding)
        self.decode_half = ConvBlock(6 * width, 2 * width, dtype, padding)
        self.decode_full = ConvBlock(3 * width, width, dtype, padding)
        self.project = nn.Conv1d(width, 1, 1, dtype=dtype)

    def grid_increment(self, inputs):
        shape = inputs.shape[:-1]
        flat = inputs.flatten(0, -2) if inputs.ndim > 1 else inputs.unsqueeze(0)
        state = flat[:, None, :self.states]
        actions = flat[:, self.states:, None].expand(-1, -1, self.states)
        grid = self.x.expand(len(flat), -1, -1)
        full = self.encode_full(torch.cat((state, actions, grid), dim=1))
        half = self.encode_half(F.avg_pool1d(full, kernel_size=2))
        low = self.bottleneck(F.avg_pool1d(half, kernel_size=2))
        up = F.interpolate(low, size=half.shape[-1], mode="nearest")
        up = self.decode_half(torch.cat((up, half), dim=1))
        up = F.interpolate(up, size=full.shape[-1], mode="nearest")
        return self.project(self.decode_full(torch.cat((up, full), dim=1))).reshape(*shape, self.states)

def build_model(recipe, transform, scales, actions, *, seed, periodic=False):
    dtype = getattr(torch, recipe.dtype)
    transform = torch.as_tensor(transform, dtype=dtype, device="cpu")
    scales = torch.as_tensor(scales, dtype=dtype, device="cpu")
    side = len(transform)
    if transform.shape != (side, side) or scales.shape != (3,) or actions < 1:
        raise ValueError("Invalid transform, scales or action dimension")
    if not torch.isfinite(scales).all() or torch.any(scales <= 0):
        raise ValueError("Scales must be finite and positive")
    if periodic:
        coordinates = torch.arange(side, dtype=dtype) / side
    else:
        coordinates = torch.arange(1, side + 1, dtype=dtype) / (side + 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if recipe.architecture == "fno":
            return FNO(transform, scales, actions, coordinates, recipe.width or historical.FNO_WIDTH)
        if recipe.architecture == "unet":
            return UNet(transform, scales, actions, coordinates, recipe.width or 32, periodic)
        return DeepONet(transform, scales, actions, coordinates, recipe.width or 128)

def as_numpy_step(model, *, batch_size=256):
    """Expose either an E10 model or a verified legacy model to NumPy readers."""
    parameter = next(model.parameters())

    def predict(q, a):
        q, a = np.asarray(q), np.asarray(a)
        if q.shape[:-1] != a.shape[:-1]:
            raise ValueError("State and action batches must align")
        q_tensor = torch.as_tensor(np.ascontiguousarray(q.reshape(-1, q.shape[-1])),
                                   device=parameter.device, dtype=parameter.dtype)
        a_tensor = torch.as_tensor(np.ascontiguousarray(a.reshape(-1, a.shape[-1])),
                                   device=parameter.device, dtype=parameter.dtype)
        with torch.no_grad():
            chunks = [model(x, u).to(device="cpu", dtype=torch.float64)
                      for x, u in zip(q_tensor.split(batch_size), a_tensor.split(batch_size))]
        return torch.cat(chunks).reshape(q.shape).numpy()

    return predict
