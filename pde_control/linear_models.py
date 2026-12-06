"""v13 LS baselines and calibration-dependent noise matching."""

from __future__ import annotations

import torch
from torch import nn

from .models import N, array64

class LeastSquaresModel(nn.Module):
    """Frozen normalized residual coefficients and equivalent modal affine map."""

    def __init__(self, weights, S, scale):
        super().__init__()
        weights, S = array64(weights), array64(S)
        self.scale = scale
        self.register_buffer("weights_normalized", weights.clone())
        modal = weights @ S * scale.delta
        state = (S.T @ modal[:N]) / scale.u + torch.eye(N, dtype=torch.float64)
        self.register_buffer("state_row", state)
        self.register_buffer("action_row", modal[N:-1] / scale.a)
        self.register_buffer("bias", modal[-1])

    def forward(self, q, a):
        return q @ self.state_row + a @ self.action_row + self.bias
