"""Logged-data policy evaluation baselines, in the E10 OPE convention."""
from __future__ import annotations

import numpy as np

NEURAL_FQE_STEPS = 15000

def _quad_features(z, triangle):
    i, j = triangle
    return np.column_stack((np.ones(len(z)), z, z[:, i] * z[:, j]))

def _inputs(train, initials, gain, old_gain, Q, R):
    q, a, y = (np.asarray(v, dtype=np.float64) for v in (train.q, train.a, train.y))
    if (q.shape != y.shape or len(q) != len(a) or not len(q)
            or not all(np.isfinite(v).all() for v in (q, a, y, initials, gain, old_gain, Q, R))):
        raise ValueError("FQE requires finite observed training transitions and policies")
    z = np.column_stack((q, a))
    scale = np.maximum(np.sqrt(np.mean(z * z, axis=0)), 1e-12)
    cost = ((q @ Q) * q).sum(axis=1) + ((a @ R) * a).sum(axis=1)
    return z / scale, y, scale, cost

def _report(value, baseline, reason=None):
    valid = np.isfinite([value, baseline]).all() and min(value, baseline) > 0
    return {"information": "free", "value": value / baseline if valid else None,
            "status": "complete" if valid else "undefined",
            "reason": None if valid else reason or "nonfinite_or_nonpositive_estimated_cost",
            "candidate_cost": value if np.isfinite(value) else None,
            "old_cost": baseline if np.isfinite(baseline) else None}

def lstd(train, initials, gain, old_gain, Q, R, *, horizon, ridge=1e-5):
    """Linear LSTD-Q on all degree-two features of state and action."""
    if horizon < 2 or ridge <= 0:
        raise ValueError("Invalid horizon or regularization")
    z, y, scale, cost = _inputs(train, initials, gain, old_gain, Q, R)
    triangle = np.triu_indices(z.shape[1])
    features = _quad_features(z, triangle)
    rhs = features.T @ cost / len(features)
    gram = features.T @ features / len(features)
    gamma = 1 - 1 / horizon

    def evaluate(k):
        next_features = _quad_features(np.column_stack((y, y @ k.T)) / scale, triangle)
        system = gram - gamma * (features.T @ next_features) / len(features)
        system.flat[::len(system) + 1] += ridge
        coefficients = np.linalg.solve(system, rhs)
        query = _quad_features(np.column_stack((initials, initials @ k.T)) / scale, triangle)
        return float((query @ coefficients).mean())

    try:
        return _report(evaluate(gain), evaluate(old_gain))
    except np.linalg.LinAlgError:
        return _report(np.nan, np.nan, "singular_lstd_system")

def neural(train, initials, gain, old_gain, Q, R, *, horizon, seed, device="cpu",
           hidden=128, steps=NEURAL_FQE_STEPS, batch_size=256, target_every=100, lr=1e-3):
    """Fixed update count, with the same sampled rows and initial net per policy."""
    import torch
    from torch import nn

    if min(hidden, steps, batch_size, target_every) < 1 or horizon < 2 or lr <= 0:
        raise ValueError("Invalid neural FQE recipe")
    z, y, scale, cost = _inputs(train, initials, gain, old_gain, Q, R)
    gamma = 1 - 1 / horizon
    cost_scale = max(float(cost.mean()), 1e-12)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    z, cost = tensor(z), tensor(cost / cost_scale)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        template = nn.Sequential(nn.Linear(z.shape[1], hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def evaluate(k):
        import copy
        model = copy.deepcopy(template).to(device)
        target = copy.deepcopy(model).requires_grad_(False)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        nxt = tensor(np.column_stack((y, y @ k.T)) / scale)
        rng = np.random.default_rng(seed)
        for step in range(steps):
            idx = torch.as_tensor(rng.integers(len(z), size=batch_size), device=device)
            estimate = model(z[idx]).squeeze(-1)
            expected = cost[idx] + gamma * target(nxt[idx]).squeeze(-1)
            loss = (estimate - expected).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (step + 1) % target_every == 0:
                target.load_state_dict(model.state_dict())
        query = tensor(np.column_stack((initials, initials @ k.T)) / scale)
        with torch.inference_mode():
            return float(model(query).mean().cpu()) * cost_scale

    return _report(evaluate(gain), evaluate(old_gain))
