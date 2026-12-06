"""Shared E9 practitioner readings, from observed physical-coordinate arrays.

This module never loads truth arrays, a plant, a controller endpoint, or a fit.
The caller supplies the already sealed LR gain and the single archived Khat.
The fixed historical validation split is used as-is; no split is made here.

Models have the project interface ``model(q, a) -> next_state``. NumPy
callables and torch Modules are supported. Arrays are path-major: n_paths
contiguous paths, each with ``steps`` transitions. Ten-step windows never cross
path boundaries. All calculations and NumPy model inputs use float64.
PE's beta_PE is an auxiliary full-state regression for the comparator only;
it never replaces the archived controller-coordinate Khat.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

SCHEMA = "e9-practitioner-readings-v1"

def _matrix(value, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"{name} must be a matrix with at least one column")
    return array

def _observations(q, a, y):
    q, a, y = (_matrix(v, name) for v, name in ((q, "q"), (a, "a"), (y, "y")))
    if q.shape != y.shape or len(q) != len(a):
        raise ValueError("Observed q/a/y shapes disagree")
    return q, a, y

def _record(name, value=None, *, reason=None, n_total=0, n_used=0, **details):
    if value is not None and not math.isfinite(value):
        raise ValueError("Internal reading value must be finite or None")
    return {
        "schema": SCHEMA,
        "information_source": "free",
        "status": "complete" if value is not None else "undefined",
        "reason": reason,
        "value": value,
        f"{name}__free": value,
        "n_total": int(n_total),
        "n_used": int(n_used),
        "finite_count": int(n_used),
        **details,
    }

def _input_problem(q, a, y=None):
    if not len(q):
        return "Observed input is empty"
    arrays = (q, a) if y is None else (q, a, y)
    if not all(np.isfinite(array).all() for array in arrays):
        return "Observed inputs contain nonfinite entries"
    return None

def _rms_norm(rows):
    """RMS Euclidean row norm, scaled to avoid avoidable squared overflow."""
    maximum = float(np.max(np.abs(rows))) if rows.size else 0.0
    if maximum == 0.0:
        return 0.0
    return maximum * float(np.sqrt(np.mean(np.square(rows / maximum).sum(axis=1))))

def _row_norm(rows):
    # np.linalg.norm squares before summing and can overflow for finite rows.
    maximum = np.max(np.abs(rows), axis=1)
    scaled = np.divide(rows, maximum[:, None], out=np.zeros_like(rows), where=maximum[:, None] > 0)
    return maximum * np.sqrt(np.square(scaled).sum(axis=1))

def predict_numpy(model, q, a, *, batch=64):
    """Run an observed next-state predictor without changing model state/device.

    Torch input dtype/device follow the model; project archived models are CPU
    float64. This helper does not call eval(), freeze(), or move the model.
    A wrong output shape is an implementation error and raises ValueError.
    Nonfinite outputs are returned so the metric can record them explicitly.
    """
    q, a = _matrix(q, "q"), _matrix(a, "a")
    if len(q) != len(a) or type(batch) is not int or batch < 1:
        raise ValueError("Predictor needs matching rows and a positive integer batch")
    if model is None:
        raise ValueError("Predictor unavailable")
    # Keep pure-array callers independent of torch unless it is installed and
    # the supplied predictor is actually a torch Module.
    try:
        import torch
    except ImportError:
        torch = None
    is_torch = torch is not None and isinstance(model, torch.nn.Module)
    if is_torch:
        tensor = next(model.parameters(), None)
        if tensor is None:
            tensor = next(model.buffers(), None)
        dtype = tensor.dtype if tensor is not None else torch.float64
        device = tensor.device if tensor is not None else "cpu"
        if not dtype.is_floating_point:
            raise ValueError("Torch predictor must use floating point inputs")
    result = []
    for start in range(0, len(q), batch):
        qb, ab = q[start:start + batch], a[start:start + batch]
        if is_torch:
            with torch.no_grad():
                predicted = model(torch.as_tensor(qb, dtype=dtype, device=device),
                                  torch.as_tensor(ab, dtype=dtype, device=device))
            if not isinstance(predicted, torch.Tensor):
                raise ValueError("Torch predictor must return a Tensor")
            predicted = predicted.detach().cpu().numpy()
        else:
            predicted = model(qb, ab)
        predicted = np.asarray(predicted, dtype=np.float64)
        if predicted.shape != qb.shape:
            raise ValueError(f"Predictor returned {predicted.shape}, expected {qb.shape}")
        result.append(predicted)
    return np.concatenate(result) if result else np.empty_like(q)

def _prediction_record(name, prediction, y):
    invalid = int(np.count_nonzero(~np.isfinite(prediction).all(axis=1)))
    if invalid:
        return _record(name, reason="Prediction contains nonfinite entries", n_total=len(y),
                       n_nonfinite_predictions=invalid)
    denominator = _rms_norm(y)
    if denominator == 0.0 or not math.isfinite(denominator):
        return _record(name, reason="Next-state RMS norm is zero or nonfinite", n_total=len(y),
                       normalization_rms=denominator if math.isfinite(denominator) else None)
    with np.errstate(over="ignore", invalid="ignore"):
        error = prediction - y
        value = _rms_norm(error) / denominator
    if not math.isfinite(value):
        return _record(name, reason="Relative prediction error is nonfinite", n_total=len(y))
    return _record(name, value, n_total=len(y), n_used=len(y), normalization_rms=denominator,
                   aggregation="RMS Euclidean error / RMS Euclidean next-state norm")

def measure_e1(model, q, a, y, *, batch=64):
    """Member-0 RMS next-state prediction error on unchanged holdout rows."""
    q, a, y = _observations(q, a, y)
    problem = _input_problem(q, a, y) or ("Member 0 unavailable" if model is None else None)
    if problem:
        return _record("e1", reason=problem, n_total=len(q))
    return _prediction_record("e1", predict_numpy(model, q, a, batch=batch), y)

def rollout_starts(*, n_rows, n_paths, steps, horizon=10):
    """Indices for all starts with a complete within-path observed action list."""
    if any(type(value) is not int or value < 1 for value in (n_paths, steps, horizon)):
        raise ValueError("n_paths, steps and horizon must be positive integers")
    if n_rows != n_paths * steps:
        raise ValueError("Path metadata does not cover exactly all observed rows")
    if horizon > steps:
        return np.empty(0, dtype=np.int64)
    return (np.arange(n_paths, dtype=np.int64)[:, None] * steps
            + np.arange(steps - horizon + 1, dtype=np.int64)[None, :]).reshape(-1)

def measure_e10(model, q, a, y, *, n_paths, steps, batch=64, horizon=10, include_pointwise=False):
    """Recorded-action horizon endpoint error, including every valid start."""
    q, a, y = _observations(q, a, y)
    starts = rollout_starts(n_rows=len(q), n_paths=n_paths, steps=steps, horizon=horizon)
    common = {"n_total": len(starts), "n_paths": n_paths, "steps": steps, "horizon": horizon,
              "aggregation": "median per-start endpoint relative Euclidean error; path boundaries respected"}
    problem = _input_problem(q, a, y) or ("Member 0 unavailable" if model is None else None)
    if problem or not len(starts):
        return _record("e10", reason=problem or "No complete within-path rollout window", **common)
    target = y[starts + horizon - 1]
    denominator = _row_norm(target)
    unresolved = int(np.count_nonzero((denominator == 0) | ~np.isfinite(denominator)))
    if unresolved:
        return _record("e10", reason="Endpoint norm is zero or nonfinite at one or more starts",
                       n_unresolved_denominators=unresolved, **common)
    state = q[starts].copy()
    for offset in range(horizon):
        state = predict_numpy(model, state, a[starts + offset], batch=batch)
        invalid = int(np.count_nonzero(~np.isfinite(state).all(axis=1)))
        if invalid:
            return _record("e10", reason="Rollout prediction contains nonfinite entries",
                           first_nonfinite_step=offset + 1, n_nonfinite_predictions=invalid, **common)
    pointwise = _row_norm(state - target) / denominator
    if not np.isfinite(pointwise).all():
        return _record("e10", reason="Endpoint relative errors are nonfinite", **common)
    details = {"pointwise": {"start_indices": starts.tolist(), "relative_error__free": pointwise.tolist()}} if include_pointwise else {}
    return _record("e10", float(np.median(pointwise)), n_used=len(starts), **common, **details)

def _ensemble_problem(models, q, a, y=None):
    if not isinstance(models, Sequence) or len(models) != 5 or any(model is None for model in models):
        return "Exactly five available same-recipe members are required, including member 0"
    return _input_problem(q, a, y)

def measure_ensemble(models, q, a, y, *, batch=64, include_pointwise=False):
    """Five-member one-step disagreement divided by global holdout RMS(y)."""
    q, a, y = _observations(q, a, y)
    problem = _ensemble_problem(models, q, a, y)
    common = {"n_total": len(q), "n_members": len(models) if isinstance(models, Sequence) else 0,
              "std_ddof": 0, "aggregation": "median row ensemble standard-deviation norm / global next-state RMS norm"}
    if problem:
        return _record("ens", reason=problem, **common)
    denominator = _rms_norm(y)
    if denominator == 0.0 or not math.isfinite(denominator):
        return _record("ens", reason="Next-state RMS norm is zero or nonfinite", **common)
    prediction = np.stack([predict_numpy(model, q, a, batch=batch) for model in models])
    invalid = int(np.count_nonzero(~np.isfinite(prediction).all(axis=(0, 2))))
    if invalid:
        return _record("ens", reason="One or more ensemble predictions are nonfinite",
                       n_nonfinite_rows=invalid, **common)
    pointwise = _row_norm(np.std(prediction, axis=0, ddof=0)) / denominator
    if not np.isfinite(pointwise).all():
        return _record("ens", reason="Ensemble standard deviation is nonfinite", **common)
    details = {"pointwise_relative_disagreement__free": pointwise.tolist()} if include_pointwise else {}
    return _record("ens", float(np.median(pointwise)), n_used=len(q), normalization_rms=denominator,
                   **common, **details)

def measure_ensemble_action(models, q, a, *, khat, gain, batch=64, include_pointwise=False):
    """Finite-response disagreement along the sealed c_q4 design deviation."""
    q, a = _matrix(q, "q"), _matrix(a, "a")
    if len(q) != len(a):
        raise ValueError("Observed q/a row counts disagree")
    common = {"n_total": len(q), "n_members": len(models) if isinstance(models, Sequence) else 0,
              "std_ddof": 0, "deviation": "q @ (sealed_LR - archived_Khat).T",
              "center": "recorded holdout action", "aggregation": "median row response standard-deviation norm / mean-response norm"}
    problem = _ensemble_problem(models, q, a)
    if problem or khat is None or gain is None:
        return _record("ens_act", reason=problem or "Archived Khat or sealed LR gain unavailable", **common)
    khat, gain = _matrix(khat, "khat"), _matrix(gain, "gain")
    if gain.shape != khat.shape or khat.shape != (a.shape[1], q.shape[1]):
        raise ValueError("Sealed gains and observed q/a shapes disagree")
    if not np.isfinite(khat).all() or not np.isfinite(gain).all():
        return _record("ens_act", reason="Archived Khat or sealed LR gain is nonfinite", **common)
    delta = q @ (gain - khat).T
    if not np.isfinite(delta).all() or not np.isfinite(a + delta).all():
        return _record("ens_act", reason="Design deviations contain nonfinite entries", **common)
    response = np.stack([predict_numpy(model, q, a + delta, batch=batch)
                         - predict_numpy(model, q, a, batch=batch) for model in models])
    invalid = int(np.count_nonzero(~np.isfinite(response).all(axis=(0, 2))))
    if invalid:
        return _record("ens_act", reason="One or more finite action responses are nonfinite",
                       n_nonfinite_rows=invalid, **common)
    denominator = _row_norm(np.mean(response, axis=0))
    unresolved = int(np.count_nonzero((denominator == 0) | ~np.isfinite(denominator)))
    if unresolved:
        return _record("ens_act", reason="Mean response norm is zero or nonfinite at one or more rows",
                       n_unresolved_denominators=unresolved, **common)
    pointwise = _row_norm(np.std(response, axis=0, ddof=0)) / denominator
    if not np.isfinite(pointwise).all():
        return _record("ens_act", reason="Finite action-response relative disagreement is nonfinite", **common)
    details = {"pointwise_relative_disagreement__free": pointwise.tolist()} if include_pointwise else {}
    return _record("ens_act", float(np.median(pointwise)), n_used=len(q), **common, **details)

def measure_pe(q, a, *, khat=None, khat_state_modes=None):
    """Classical PE from full-state no-intercept observed action regression.

    beta_PE is solely a comparator residual fit. It is never a controller gain
    or a replacement coordinate chart. Compatibility arguments khat and
    khat_state_modes are deliberately ignored; all observed state columns enter
    the primary comparator per execution-plan definition and manager M007.
    """
    q, a = _matrix(q, "q"), _matrix(a, "a")
    if len(q) != len(a):
        raise ValueError("Observed training q/a row counts disagree")
    common = {"n_total": len(q), "covariance_ddof": 1, "covariance_centered": True,
              "fit": "beta_PE = numpy.linalg.lstsq(all observed training state columns, observed actions, rcond=None); no intercept",
              "fitted_state_modes": q.shape[1], "lstsq_rcond": None,
              "controller_Khat_modified": False,
              "rank_threshold_definition": "numpy rcond=None: machine precision times max(n_rows,n_columns) relative to largest singular value"}
    problem = _input_problem(q, a)
    if problem or len(q) < 2:
        reason = problem or "At least two rows are required for covariance"
        return _record("PE", reason=reason, **common)
    from hashlib import sha256

    input_digest = sha256()
    for label, array in (("observed_training_q", q), ("observed_training_a", a)):
        input_digest.update(f"{label}:shape={array.shape}:dtype=<f8:".encode("ascii"))
        input_digest.update(np.asarray(array, dtype="<f8", order="C").tobytes())
    common["input_sha256"] = input_digest.hexdigest()
    common["input_hash_encoding"] = "SHA256 of q then a; ASCII label:shape=(rows, columns):dtype=<f8: followed by C-order little-endian float64 bytes"
    coefficient, lstsq_residuals, rank, singular = np.linalg.lstsq(q, a, rcond=None)
    common.update(beta_PE=coefficient.tolist(), numerical_rank=int(rank),
                  singular_values=singular.tolist(), lstsq_residual_sum_squares=lstsq_residuals.tolist())
    if not np.isfinite(coefficient).all():
        return _record("PE", reason="Full-state action regression is nonfinite", **common)
    residual = a - q @ coefficient
    if not np.isfinite(residual).all():
        return _record("PE", reason="Residualized training actions are nonfinite", **common)
    normal = q.T @ residual
    normal_scale = max(float(np.linalg.norm(q)) * float(np.linalg.norm(a)), np.finfo(np.float64).tiny)
    normal_relative = float(np.linalg.norm(normal)) / normal_scale
    common["normal_equation_relative_residual"] = normal_relative
    common["normal_equation_tolerance"] = 1e-10
    if not math.isfinite(normal_relative) or normal_relative > 1e-10:
        return _record("PE", reason="Full-state action fit does not satisfy the least-squares normal equation", **common)
    residual_centered, action_centered = (v - v.mean(axis=0) for v in (residual, a))
    covariance_residual = residual_centered.T @ residual_centered / (len(q) - 1)
    covariance_action = action_centered.T @ action_centered / (len(q) - 1)
    if not np.isfinite(covariance_residual).all() or not np.isfinite(covariance_action).all():
        return _record("PE", reason="Action covariance contains nonfinite entries", **common)
    eigen_residual = np.linalg.eigvalsh(covariance_residual)
    eigen_action = np.linalg.eigvalsh(covariance_action)
    denominator = float(eigen_action[-1])
    numerator = float(eigen_residual[0])
    common.update(residual_covariance_eigenvalues=eigen_residual.tolist(),
                  action_covariance_eigenvalues=eigen_action.tolist())
    if denominator <= 0:
        return _record("PE", reason="Largest action covariance eigenvalue is zero or negative", **common)
    # A symmetric covariance is PSD. Clip only negative floating-point noise;
    # never clip a negative eigenvalue beyond its documented numerical bound.
    cutoff = 100 * np.finfo(np.float64).eps * max(float(np.max(np.abs(eigen_residual))), denominator)
    common["negative_eigenvalue_roundoff_bound"] = cutoff
    if numerator < -cutoff:
        return _record("PE", reason="Residual covariance has a materially negative eigenvalue", **common)
    value = max(numerator, 0.0) / denominator
    return _record("PE", value, n_used=len(q), **common)
