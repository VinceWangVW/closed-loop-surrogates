"""Constant-affine surrogate with deviation coordinates and frozen compensation."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from pde_control import models

from pde_control.e2.l3.variants import InterfaceMixin

class ConstantDeviation(InterfaceMixin, models.ResidualModel):
    def __init__(self, reference, deviation):
        super().__init__(reference.S, reference.scale)
        self.f_branch, self.trunk = deepcopy(reference.f_branch), deepcopy(reference.trunk)
        self.b0 = nn.Parameter(reference.b0.detach().clone())
        self.register_buffer("x", reference.x.detach().clone())
        self.register_buffer("k_hat", models.array64(deviation["k_hat"]).clone())
        self.register_buffer("residual_rms", models.array64(deviation["residual_rms_component"]).clone())
        self.B_dev = nn.Parameter(reference.B.detach().clone() * (self.residual_rms / self.scale.a))
        self.B0 = nn.Parameter(reference.B.detach().clone(), requires_grad=False)
        for name in ("_modal_trunk", "_modal_bias", "_modal_Bdev", "_modal_B0"):
            self.register_buffer(name, None, persistent=False)

    def grid_input(self, q, a):
        return torch.cat((q @ self.S.T / self.scale.u,
                          (a - q @ self.k_hat.T) / self.residual_rms), dim=-1)

    def grid_increment(self, inputs):
        state, deviation = inputs[:, :64], inputs[:, 64:]
        q = (state * self.scale.u) @ self.S
        graph_action = q @ self.k_hat.T / self.scale.a
        return self.f_branch(state) @ self.trunk(self.x).T + deviation @ self.B_dev + graph_action @ self.B0 + self.b0

    def forward(self, q, a):
        inputs = self.grid_input(q, a)
        graph_action = q @ self.k_hat.T / self.scale.a
        if self._modal_trunk is None:
            grid = self.f_branch(inputs[:, :64]) @ self.trunk(self.x).T + inputs[:, 64:] @ self.B_dev + graph_action @ self.B0 + self.b0
            return q + self.scale.delta * (grid @ self.S)
        increment = (self.f_branch(inputs[:, :64]) @ self._modal_trunk + inputs[:, 64:] @ self._modal_Bdev
                     + graph_action @ self._modal_B0 + self._modal_bias)
        return q + self.scale.delta * increment

    @torch.no_grad()
    def freeze(self):
        super().freeze()
        self._modal_trunk = self.trunk(self.x).T @ self.S
        self._modal_bias = self.b0 * self.S.sum(dim=0)
        self._modal_Bdev, self._modal_B0 = self.B_dev @ self.S, self.B0 @ self.S
        return self

    def train(self, mode=True):
        if mode:
            self._modal_trunk = self._modal_bias = self._modal_Bdev = self._modal_B0 = None
        return super().train(mode)
