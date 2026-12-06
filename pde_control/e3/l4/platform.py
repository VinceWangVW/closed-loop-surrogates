"""W4 sine-Galerkin plant. Actions are held fixed for each physical DT."""
from dataclasses import dataclass
from math import factorial

import numpy as np

from pde_control.platform import DT, N, REACTION, Platform, make_platform

def _phi_functions(z):
    """Stable phi_1, phi_2, phi_3 for real ETD coefficients."""
    small = np.abs(z) < 0.05
    safe = np.where(small, 1.0, z)
    phi1 = np.expm1(safe) / safe
    phi2 = (phi1 - 1) / safe
    phi3 = (phi2 - 0.5) / safe
    for order, output in enumerate((phi1, phi2, phi3), 1):
        t = np.full(np.count_nonzero(small), 1 / factorial(order))
        series = t.copy()
        for degree in range(1, 9):
            t *= z[small] / (order + degree)
            series += t
        output[small] = series
    return phi1, phi2, phi3

@dataclass(frozen=True)
class IntegratorCoefficients:
    basis: np.ndarray
    projection: np.ndarray
    exp: np.ndarray
    exp_half: np.ndarray
    force: np.ndarray
    force_half: np.ndarray
    phi1_h: np.ndarray
    phi2_h: np.ndarray
    phi1_half_h: np.ndarray
    rk4_1: np.ndarray
    rk4_2: np.ndarray
    rk4_3: np.ndarray

def _coefficients(base, substeps, points):
    modes = np.arange(1, N + 1, dtype=np.float64)
    x = np.arange(1, points + 1, dtype=np.float64) / (points + 1)
    # q represents coefficients of sqrt(2) sin(k pi x) in L2(0,1).
    basis = np.sqrt(2.0) * np.sin(np.pi * x[:, None] * modes)
    projection = basis / (points + 1)
    lam = REACTION - (np.pi * modes) ** 2
    actuator = base.gamma / (np.expm1(DT * lam) / lam)[:, None]
    h = DT / substeps
    z = h * lam
    phi1, phi2, phi3 = _phi_functions(z)
    half = h / 2 * _phi_functions(z / 2)[0]
    return IntegratorCoefficients(
        basis, projection, np.exp(z), np.exp(z / 2),
        actuator * (h * phi1)[:, None], actuator * half[:, None],
        h * phi1, h * phi2, half,
        h * (phi1 - 3 * phi2 + 4 * phi3),
        h * (2 * phi2 - 4 * phi3), h * (4 * phi3 - phi2),
    )

def _nonlinear(q, c, beta):
    u = q @ c.basis.T
    return (u * u * u) @ c.projection * (-beta)

def _step(q, a, c, beta, substeps, method):
    forcing = a @ c.force.T
    if beta == 0:
        for _ in range(substeps):
            q = q * c.exp + forcing
        return q
    if method == "etd2":
        for _ in range(substeps):
            nq = _nonlinear(q, c, beta)
            trial = q * c.exp + forcing + c.phi1_h * nq
            q = trial + c.phi2_h * (_nonlinear(trial, c, beta) - nq)
        return q
    forcing_half = a @ c.force_half.T
    for _ in range(substeps):
        nq = _nonlinear(q, c, beta)
        half_linear = q * c.exp_half + forcing_half
        u = half_linear + c.phi1_half_h * nq
        nu = _nonlinear(u, c, beta)
        v = half_linear + c.phi1_half_h * nu
        nv = _nonlinear(v, c, beta)
        w = u * c.exp_half + forcing_half + c.phi1_half_h * (2 * nv - nq)
        q = (q * c.exp + forcing + c.rk4_1 * nq + c.rk4_2 * (nu + nv)
             + c.rk4_3 * _nonlinear(w, c, beta))
    return q

class NonlinearPlatform:
    """NumPy plant and matched differentiable Torch callable in physical units.

    q has shape (..., 64), a has shape (..., 3). Gains use a=q @ K.T.
    ``phi``/``gamma``/``k_star``/``k_lr`` are exposed as origin-linearized
    quantities. Use simulated outcomes and a separately fitted nonlinear oracle.
    """

    def __init__(self, beta, *, substeps, points=129, method="etd2", base=None):
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        if int(substeps) != substeps or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if int(points) != points or points < 2 * N + 1:
            raise ValueError("Cubic projection requires at least 129 internal points")
        if method not in {"etd2", "etdrk4"}:
            raise ValueError(f"Unsupported integrator: {method}")
        self.base: Platform = make_platform() if base is None else base
        self.beta = float(beta)
        self.substeps = int(substeps)
        self.points = int(points)
        self.method = method
        self.coefficients = _coefficients(self.base, self.substeps, self.points)
        self.phi, self.gamma = self.base.phi, self.base.gamma
        self.k_old, self.k_star, self.k_lr = self.base.k_old, self.base.k_star, self.base.k_lr
        self.sigma0, self.Q, self.R, self.S = self.base.sigma0, self.base.Q, self.base.R, self.base.S

    @property
    def specification(self):
        return {"beta": self.beta, "substeps": self.substeps, "points": self.points,
                "method": self.method, "dt": DT, "modes": N,
                "information_source": "truth"}

    def true_step(self, q, a):
        q = np.asarray(q, dtype=np.float64)
        a = np.asarray(a, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            return _step(q, a, self.coefficients, self.beta, self.substeps, self.method)

    def differentiable(self, *, dtype=None, device=None):
        """Create a fixed-step torch(q, a) callable, differentiable in q and a."""
        import torch

        dtype = torch.float64 if dtype is None else dtype
        buffers = {name: torch.as_tensor(value, dtype=dtype, device=device)
                   for name, value in vars(self.coefficients).items()}
        coefficients = IntegratorCoefficients(**buffers)

        def forward(q, a):
            return _step(q, a, coefficients, self.beta, self.substeps, self.method)

        return forward
