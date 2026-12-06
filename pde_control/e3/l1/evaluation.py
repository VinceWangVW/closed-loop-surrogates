"""Paired E3 truth evaluation. Policy and true-step callbacks use physical batches."""

import numpy as np

TAIL_WINDOW = 20

def _quadratic(x, matrix):
    return np.sum((x @ matrix) * x, axis=1)

def _as_batch(value, shape, name):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape:
        raise ValueError(f"{name} returned {result.shape}; expected {shape}")
    return result

def _old_tail(q, *, true_step, Q, R, old_gain):
    """Numerical old-policy continuation for a nonlinear platform."""
    total = np.zeros(len(q), dtype=np.float64)
    recent = np.empty((TAIL_WINDOW, len(q)), dtype=np.float64)
    bad = ~np.isfinite(q).all(axis=1)
    q = np.where(bad[:, None], 0, q)
    for step in range(1000):
        a = q @ old_gain.T
        q_next = _as_batch(true_step(q, a), q.shape, "true_step")
        cost = _quadratic(q, Q) + _quadratic(a, R)
        total += cost
        bad |= ~np.isfinite(total) | ~np.isfinite(q_next).all(axis=1)
        q = np.where(bad[:, None], 0, q_next)
        recent[step % TAIL_WINDOW] = np.where(bad, 0, cost)
        if step >= TAIL_WINDOW - 1 and np.all(recent <= 1e-12):
            return np.where(bad, np.inf, total), step + 1, True
    return np.where(bad, np.inf, total), 1000, False
