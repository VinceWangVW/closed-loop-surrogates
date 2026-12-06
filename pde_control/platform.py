"""Exact finite-dimensional P-RD model and closed-loop sampling (v13 P118–130)."""
from dataclasses import dataclass
import hashlib
import math
import struct

import numpy as np
from scipy import linalg

N = 64
P = 8
DT = 0.01
REACTION = 48.0
CENTERS = (0.23, 0.51, 0.78)
WIDTH = 0.05
QUADRATURE_POINTS = 20001
Q_RMS = 0.02805
A_RMS = 22.118
PROCESS_STD = 1e-3 * Q_RMS
R_NEW = 2e-5

def radius(matrix):
    return float(np.max(np.abs(linalg.eigvals(matrix))))

def dlqr(phi, gamma, Q, R):
    P_value = linalg.solve_discrete_are(phi, gamma, Q, R)
    K = -linalg.solve(R + gamma.T @ P_value @ gamma, gamma.T @ P_value @ phi,
                      assume_a='pos')
    if radius(phi + gamma @ K) >= 1:
        raise linalg.LinAlgError('DARE solution does not stabilize the design model')
    return K

def cost_matrix(phi, gamma, Q, R, K):
    closed = phi + gamma @ K
    return linalg.solve_discrete_lyapunov(closed.T, Q + K.T @ R @ K,
                                          method='bilinear')

@dataclass(frozen=True)
class Platform:
    phi: np.ndarray
    gamma: np.ndarray
    k_old: np.ndarray
    sigma0: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    S: np.ndarray
    x: np.ndarray
    k_star: np.ndarray
    k_lr: np.ndarray
    J_star: float
    J_old: float

    def true_step(self, q, a):
        return q * self.phi.diagonal() + a @ self.gamma.T

    def rprime(self, K):
        K = np.asarray(K)
        if not np.isfinite(K).all():
            return math.inf
        if radius(self.phi + self.gamma @ K) >= 1:
            return math.inf
        value = np.trace(cost_matrix(self.phi, self.gamma, self.Q, self.R, K) @ self.sigma0)
        return float((value - self.J_star) / (self.J_old - self.J_star))

    @property
    def oracle_lr_rprime(self):
        return self.rprime(self.k_lr)

def make_platform():
    k = np.arange(1, N + 1, dtype=np.float64)
    mu = REACTION - (np.pi * k) ** 2
    x_quad = np.linspace(0.0, 1.0, QUADRATURE_POINTS)
    b = np.exp(-0.5 * ((x_quad[:, None] - CENTERS) / WIDTH) ** 2)
    sine = np.sqrt(2.0) * np.sin(np.pi * x_quad[:, None] * k)
    trapezoid = b.copy()
    trapezoid[[0, -1]] *= 0.5
    coefficients = sine.T @ trapezoid / (QUADRATURE_POINTS - 1)
    phi = np.diag(np.exp(DT * mu))
    gamma = coefficients * (np.expm1(DT * mu) / mu)[:, None]
    diagonal = ((np.pi * k) ** 2 + 9.0) ** -2
    sigma0 = np.diag(diagonal / diagonal.sum())
    Q, R = np.eye(N), R_NEW * np.eye(3)
    k_old = np.zeros((3, N))
    k_old[:, :3] = linalg.solve(gamma[:3], np.diag([.9, .95, .5]) - phi[:3, :3])
    k_star = dlqr(phi, gamma, Q, R)
    k_lr = np.zeros_like(k_old)
    k_lr[:, :P] = dlqr(phi[:P, :P], gamma[:P], Q[:P, :P], R)
    J_star = float(np.trace(cost_matrix(phi, gamma, Q, R, k_star) @ sigma0))
    J_old = float(np.trace(cost_matrix(phi, gamma, Q, R, k_old) @ sigma0))
    x = k / (N + 1)
    S = np.sqrt(2.0 / (N + 1)) * np.sin(np.pi * x[:, None] * k)
    return Platform(phi, gamma, k_old, sigma0, Q, R, S, x, k_star, k_lr, J_star, J_old)

@dataclass(frozen=True)
class Dataset:
    q: np.ndarray
    a: np.ndarray
    y: np.ndarray
    y_clean: np.ndarray
    sigma: float
    seed: int
    n_paths: int
    steps: int

    def fingerprint(self):
        digest = hashlib.sha256(struct.pack('>dQII', self.sigma, self.seed,
                                            self.n_paths, self.steps))
        for array in (self.q, self.a, self.y, self.y_clean):
            digest.update(array.astype('<f8', copy=False).tobytes())
        return digest.hexdigest()

def generate_data(p, sigma, seed, n_paths=100, steps=100, *, process_std=PROCESS_STD):
    """Path-major flattened transitions. Draw independent blocks in order q0, ξ, w."""
    if sigma < 0 or process_std < 0 or n_paths < 1 or steps < 1:
        raise ValueError('invalid sampling configuration')
    rng = np.random.default_rng(seed)
    state = rng.standard_normal((n_paths, N)) * np.sqrt(p.sigma0.diagonal())
    excitation = sigma * A_RMS * rng.standard_normal((n_paths, steps, 3))
    disturbance = process_std * rng.standard_normal((n_paths, steps, N))
    q = np.empty((n_paths, steps, N))
    a = np.empty((n_paths, steps, 3))
    y, y_clean = np.empty_like(q), np.empty_like(q)
    for step in range(steps):
        action = state @ p.k_old.T + excitation[:, step]
        clean = p.true_step(state, action)
        next_state = clean + disturbance[:, step]
        q[:, step], a[:, step] = state, action
        y[:, step], y_clean[:, step] = next_state, clean
        state = next_state
    return Dataset(q.reshape(-1, N), a.reshape(-1, 3), y.reshape(-1, N),
                   y_clean.reshape(-1, N), float(sigma), seed, n_paths, steps)
