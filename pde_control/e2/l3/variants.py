"""Four residual DeepONet variants, with explicit coordinate compensation.

The observed q/a/y alone determine normalization and the deviation regression.
Truth dynamics and old feedback are deliberately absent from all constructors.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

import math

import torch
from torch import nn

from pde_control import models
from .identity import VARIANTS

class InterfaceMixin:
    def step(self, q, a):
        return self(q, a)

    def increment(self, q, a):
        return self(q, a) - q

    def jacobian_action(self, q, a, *, create_graph=False):
        """Batch action Jacobian in modal coordinates, shape [batch,64,3]."""
        with torch.enable_grad():
            actions = models.array64(a).detach().clone().requires_grad_(True)
            value = self(models.array64(q), actions)
            columns = [torch.autograd.grad(value[:, j].sum(), actions, retain_graph=True,
                                           create_graph=create_graph)[0] for j in range(64)]
            result = torch.stack(columns, dim=1)
        return result if create_graph else result.detach()

def _state_mlp(width, output):
    layers = nn.Sequential(nn.Linear(64, width, dtype=models.DTYPE), nn.Tanh(),
                           nn.Linear(width, width, dtype=models.DTYPE), nn.Tanh(),
                           nn.Linear(width, output, dtype=models.DTYPE))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    return layers

class DeviationDeepONet(InterfaceMixin, models.DeepONet):
    """Original topology, reparameterized first layer; same initial function."""
    def __init__(self, S, scale, k_hat, residual_rms):
        super().__init__(S, scale, width=128)
        self.register_buffer("k_hat", models.array64(k_hat).clone())
        self.register_buffer("residual_rms", models.array64(residual_rms).clone())
        with torch.no_grad():
            weight = self.branch[0].weight
            action = weight[:, 64:].clone()
            transform = (scale.u / scale.a) * self.S @ self.k_hat.T
            weight[:, :64].add_(action @ transform.T)
            weight[:, 64:].mul_(float(residual_rms) / scale.a)

    def grid_input(self, q, a):
        return torch.cat((q @ self.S.T / self.scale.u,
                          (a - q @ self.k_hat.T) / self.residual_rms), dim=-1)

class AffineDeepONet(InterfaceMixin, models.ResidualModel):
    """State branches f/G with one shared trunk, affine in physical action.

    V-aff-dev stores an immutable initial-G state feature in f. This matches
    V-aff's entire initial function while changing the trainable action input
    scale. The frozen feature is reported separately from trainable parameters.
    """
    def __init__(self, S, scale, *, variant, k_hat=None, residual_rms=None):
        super().__init__(S, scale)
        self.variant = variant
        self.f_branch = _state_mlp(64, 64)
        self.g_branch = _state_mlp(64, 3 * 64)
        self.trunk = models._mlp(1, 128)
        self.b0 = nn.Parameter(torch.zeros((), dtype=models.DTYPE))
        self.register_buffer("x", torch.arange(1, 65, dtype=models.DTYPE).reshape(-1, 1) / 65)
        self.register_buffer("_modal_trunk", None, persistent=False)
        self.register_buffer("_modal_bias", None, persistent=False)
        # Match the initial action-channel scale of a 67-input base branch.
        with torch.no_grad():
            self.g_branch[-1].weight.mul_(1 / math.sqrt(67))
        self.g_initial = None
        self.register_buffer("k_hat", None)
        self.register_buffer("residual_rms", None)
        if variant == "V-aff-dev":
            self.k_hat = models.array64(k_hat).clone()
            self.residual_rms = models.array64(residual_rms).clone()
            self.g_initial = deepcopy(self.g_branch).requires_grad_(False)
            with torch.no_grad():
                self.g_branch[-1].weight.mul_(float(residual_rms) / scale.a)
                self.g_branch[-1].bias.mul_(float(residual_rms) / scale.a)

    def grid_input(self, q, a):
        actions = a / self.scale.a if self.k_hat is None else (a - q @ self.k_hat.T) / self.residual_rms
        return torch.cat((q @ self.S.T / self.scale.u, actions), dim=-1)

    def _coefficients(self, inputs):
        state, actions = inputs[:, :64], inputs[:, 64:]
        coefficients = self.f_branch(state)
        gains = self.g_branch(state).reshape(-1, 3, 64)
        if self.g_initial is not None:
            modal = (state * self.scale.u) @ self.S
            graph_action = modal @ self.k_hat.T / self.scale.a
            initial_gain = self.g_initial(state).reshape(-1, 3, 64)
            coefficients = coefficients + torch.einsum("nak,na->nk", initial_gain, graph_action)
        return coefficients + torch.einsum("nak,na->nk", gains, actions)

    def grid_increment(self, inputs):
        return self._coefficients(inputs) @ self.trunk(self.x).T + self.b0

    def forward(self, q, a):
        if self._modal_trunk is None:
            return super().forward(q, a)
        increment = self._coefficients(self.grid_input(q, a)) @ self._modal_trunk + self._modal_bias
        return q + self.scale.delta * increment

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

class ConstantAffineDeepONet(InterfaceMixin, models.ResidualModel):
    """V-aff0: state-only f plus an unconstrained state-independent grid B."""
    def __init__(self, S, scale):
        super().__init__(S, scale)
        self.f_branch = _state_mlp(128, 64)
        self.trunk = models._mlp(1, 128)
        self.B = nn.Parameter(torch.empty(3, 64, dtype=models.DTYPE))
        nn.init.xavier_normal_(self.B, gain=1 / math.sqrt(67))
        self.b0 = nn.Parameter(torch.zeros((), dtype=models.DTYPE))
        self.register_buffer("x", torch.arange(1, 65, dtype=models.DTYPE).reshape(-1, 1) / 65)
        self.register_buffer("_modal_trunk", None, persistent=False)
        self.register_buffer("_modal_bias", None, persistent=False)
        self.register_buffer("_modal_B", None, persistent=False)

    def grid_increment(self, inputs):
        return self.f_branch(inputs[:, :64]) @ self.trunk(self.x).T + inputs[:, 64:] @ self.B + self.b0

    def forward(self, q, a):
        if self._modal_trunk is None:
            return super().forward(q, a)
        inputs = self.grid_input(q, a)
        increment = self.f_branch(inputs[:, :64]) @ self._modal_trunk + inputs[:, 64:] @ self._modal_B + self._modal_bias
        return q + self.scale.delta * increment

    @torch.no_grad()
    def freeze(self):
        super().freeze()
        self._modal_trunk = self.trunk(self.x).T @ self.S
        self._modal_bias = self.b0 * self.S.sum(dim=0)
        self._modal_B = self.B @ self.S
        return self

    def train(self, mode=True):
        if mode:
            self._modal_trunk = self._modal_bias = self._modal_B = None
        return super().train(mode)

def build_variant(S, scale, *, variant, init_seed, deviation=None):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown W3 variant: {variant}")
    if not isinstance(scale, models.Scale):
        scale = models.Scale(**scale)
    if not all(math.isfinite(v) and v > 0 for v in asdict(scale).values()):
        raise ValueError("Positive observed-only normalization is required")
    if "dev" in variant and deviation is None:
        raise ValueError("Deviation variants need observed-log regression")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(init_seed))
        if variant == "V-dev":
            return DeviationDeepONet(S, scale, deviation["k_hat"], deviation["residual_rms_component"])
        if variant == "V-aff0":
            return ConstantAffineDeepONet(S, scale)
        return AffineDeepONet(S, scale, variant=variant,
                             k_hat=deviation["k_hat"] if deviation else None,
                             residual_rms=deviation["residual_rms_component"] if deviation else None)
