"""Protocol v1 free readings and post-evaluation truth diagnostics."""
from __future__ import annotations

import numpy as np

from pde_control.e2.l4.slopes import _fit, _slopes
from pde_control.e5.l2.readings import DEFINITIONS
from pde_control.e9.l2.readings import (
    measure_e1, measure_e10, measure_ensemble, measure_ensemble_action,
    measure_pe, predict_numpy,
)

def d0(model, q, a, y, paths, *, estimated_old_gain=None):
    """Frozen FWL core with variable state/action dimensions and path lengths."""
    q, a, y = (np.asarray(x, dtype=np.float64) for x in (q, a, y))
    if q.ndim != 2 or a.ndim != 2 or q.shape != y.shape or len(a) != len(q):
        raise ValueError("D0 input matrices do not match")
    paths = tuple(np.asarray(path, dtype=np.int64) for path in paths)
    if any(path.ndim != 1 or not len(path) for path in paths):
        raise ValueError("D0 requires nonempty one-dimensional resampling units")
    if not paths or not np.array_equal(np.sort(np.concatenate(paths)), np.arange(len(q))):
        raise ValueError("D0 path boundaries must cover each observation exactly once")
    spec = DEFINITIONS["D0"]["bootstrap"]
    meta = {"information": "free", "n_paths": len(paths), "bootstrap_seed": spec["seed"],
            "bootstrap_replicates": spec["replicates"]}
    if not all(np.isfinite(x).all() for x in (q, a, y)):
        return {**meta, "status": "nonfinite_observations", "value": None}
    design = np.column_stack((q, np.ones(len(q))))
    coef, _, _ = _fit(design, a)
    if np.linalg.norm(a - design @ coef) <= 1e-6 * np.linalg.norm(a):
        return {**meta, "status": "insufficient_residual_action_rms", "value": None}
    prediction = predict_numpy(model, q, a, batch=256)
    if not np.isfinite(prediction).all():
        return {**meta, "status": "nonfinite_prediction", "value": None}
    # Observed-data centering preserves historical replay arithmetic. The
    # subsequent full-state residualization also supports using raw actions.
    delta = a if estimated_old_gain is None else a - q @ np.asarray(estimated_old_gain).T
    full, status = _slopes(q, delta, y, prediction)
    if full is None:
        return {**meta, "status": status, "value": None}
    rng = np.random.default_rng(spec["seed"])
    samples = []
    for _ in range(spec["replicates"]):
        idx = np.concatenate([paths[i] for i in rng.integers(0, len(paths), len(paths))])
        item, _ = _slopes(q[idx], delta[idx], y[idx], prediction[idx])
        if item is not None and np.isfinite([item["projection"], item["relative_difference"]]).all():
            samples.append((item["projection"], item["relative_difference"]))
    record = {**meta, **full, "bootstrap_valid": len(samples)}
    if len(samples) < 180:
        return {**record, "status": "insufficient_finite_bootstraps", "value": None}
    spread = np.std(samples, axis=0, ddof=1)
    intervals = np.quantile(samples, [.025, .975], axis=0)
    return {**record, "status": "complete" if spread[0] <= .25 else "data_cannot_judge",
            "value": full["relative_difference"], "projection_se": float(spread[0]),
            "relative_difference_se": float(spread[1]),
            "projection_interval_95": intervals[:, 0].tolist(),
            "relative_difference_interval_95": intervals[:, 1].tolist()}

def lcons(model, log):
    """Frozen E9 H13 first-window Frobenius error per held-out LOG path."""
    if log.steps != 100 or len(log.q) != log.n_paths * 100:
        raise ValueError("L_cons requires the paired held-out complete LOG bank")
    n = log.n_paths
    q, y = (np.asarray(array).reshape(n, 100, -1) for array in (log.q, log.y))
    if not np.array_equal(q[:, 1:], y[:, :-1]):
        raise ValueError("L_cons paths must preserve the observed time adjacency")
    offsets = np.arange(n) * 100
    state = q[:, 0].copy()
    predicted = []
    for step in range(10):
        state = predict_numpy(model, state, log.a[offsets + step])
        predicted.append(state)
    target = y[:, :10].reshape(n, -1)
    predicted = np.stack(predicted, axis=1).reshape(n, -1)
    den = np.linalg.norm(target, axis=1)
    if (den <= 0).any() or not (np.isfinite(predicted).all() and np.isfinite(target).all()):
        return None
    return float(np.median(np.linalg.norm(predicted - target, axis=1) / den))

def observed_e10(model, q, a, y, paths):
    """E9 window definition on heterogeneous whole paths (Experiment C)."""
    from numpy.lib.stride_tricks import sliding_window_view

    windows = [sliding_window_view(np.asarray(path), 10) for path in paths if len(path) >= 10]
    if not windows:
        return {"value": None, "status": "undefined", "information": "free", "n_total": 0}
    index = np.concatenate(windows)
    label = y[index[:, -1]]
    state = q[index[:, 0]]
    for index_at_step in index.T:
        state = predict_numpy(model, state, a[index_at_step])
    den = np.linalg.norm(label, axis=1)
    if (den <= 0).any() or not np.isfinite(state).all() or not np.isfinite(den).all():
        return {"value": None, "status": "undefined", "information": "free", "n_total": len(index)}
    error = np.linalg.norm(state - label, axis=1) / den
    value = float(np.median(error)) if np.isfinite(error).all() else None
    return {"value": value, "status": "complete" if value is not None else "undefined",
            "information": "free", "n_total": len(index)}

def free_background(models, *, train, validation, log, estimated_old_gain, lr_gain,
                    paths=None):
    """Observed-data readings computed before all true endpoints."""
    q, a, y = validation.q, validation.a, validation.y
    if paths is None:
        paths = np.arange(len(q)).reshape(-1, validation.steps)
        e10 = measure_e10(models[0], q, a, y, n_paths=len(paths), steps=validation.steps)
    else:
        e10 = observed_e10(models[0], q, a, y, paths)
    consistency = lcons(models[0], log)
    reads = {
        "D0": d0(models[0], q, a, y, paths, estimated_old_gain=estimated_old_gain),
        "e1": measure_e1(models[0], q, a, y),
        "e10": e10,
        "PE": measure_pe(train.q, train.a),
        "L_cons": {"value": consistency, "information": "free",
                   "status": "complete" if consistency is not None else "undefined"},
    }
    if len(models) == 5:
        reads["ens_log"] = measure_ensemble(models, q, a, y)
        reads["ens_act"] = measure_ensemble_action(models, q, a, khat=estimated_old_gain, gain=lr_gain)
    return reads

def _rollout(model, policy, initials, q_cost, r_cost, horizon, *, query_trace=False):
    if hasattr(policy, "reset"):
        policy.reset()
    q = np.asarray(initials, dtype=np.float64).copy()
    cost = np.zeros(len(q))
    states, actions = [], []
    for _ in range(horizon):
        a = np.asarray(policy(q), dtype=np.float64)
        if not np.isfinite(a).all():
            return np.inf, None
        if query_trace:
            states.append(q)
            actions.append(a)
        with np.errstate(over="ignore", invalid="ignore"):
            cost += ((q @ q_cost) * q).sum(axis=1) + ((a @ r_cost) * a).sum(axis=1)
        if not np.isfinite(cost).all():
            return np.inf, None
        q = predict_numpy(model, q, a)
        if not np.isfinite(q).all():
            return np.inf, None
    return float(cost.mean()), (np.concatenate(states), np.concatenate(actions)) if query_trace else None

def _ratio(num, den):
    return num / den if np.isfinite(num) and np.isfinite(den) and den > 0 else None

def _metric(value):
    return {"value": value, "status": "complete" if value is not None else "undefined",
            "information": "free"}

def policy_readings(models, policy, *, old_gain, initials, Q, R, horizon, next_state_rms,
                    mpc=False):
    """Policy-specific free readings from proxy dynamics and observed old gain."""
    def old(q):
        return q @ old_gain.T

    primary, trace = _rollout(models[0], policy, initials, Q, R, horizon, query_trace=True)
    old_cost = _rollout(models[0], old, initials, Q, R, horizon)[0]
    out = {"ope_design": _ratio(primary, old_cost), "ens_rollout": None, "action_deviation": None}
    if trace is not None:
        q, a = trace
        ae = old(q)
        out["action_deviation"] = _ratio(np.linalg.norm(a - ae), np.linalg.norm(ae))
        if len(models) == 5 and next_state_rms > 0:
            predictions = np.stack([predict_numpy(m, q, a) for m in models])
            if np.isfinite(predictions).all():
                out["ens_rollout"] = float(
                    np.median(np.linalg.norm(predictions.std(axis=0), axis=-1)) / next_state_rms)
    if not mpc:
        out["ope_cross"] = None
        if len(models) == 5:
            member_costs = [_rollout(m, policy, initials, Q, R, horizon)[0] for m in models[1:]]
            old_costs = [_rollout(m, old, initials, Q, R, horizon)[0] for m in models[1:]]
            out["ope_cross"] = _ratio(float(np.mean(member_costs)), float(np.mean(old_costs)))
    return {key: _metric(value) for key, value in out.items()}

def truth_readings(proxy, true_step, initials, *, true_old_gain, lr_gain):
    """Truth at the fixed design initial bank, after all endpoints."""
    q = np.asarray(initials, dtype=np.float64)
    quartile = np.array_split(np.argsort(np.linalg.norm(q, axis=1), kind="stable"), 4)[3]
    q = q[quartile]
    a_old = q @ true_old_gain.T
    a_lr = q @ lr_gain.T
    true_graph = true_step(q, a_old)
    proxy_graph = predict_numpy(proxy, q, a_old)
    true_response = true_step(q, a_lr) - true_graph
    proxy_response = predict_numpy(proxy, q, a_lr) - proxy_graph
    response_scale = np.square(true_response).sum(axis=1)
    graph_scale = np.linalg.norm(true_graph - q, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (proxy_response * true_response).sum(axis=1) / response_scale
        graph_error = np.linalg.norm(proxy_graph - true_graph, axis=1) / graph_scale
    return {
        name: {"value": float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else None,
               "finite": int(np.isfinite(x).sum()), "total": len(x), "information": "truth"}
        for name, x in (("c", c), ("state_error", graph_error))
    }
