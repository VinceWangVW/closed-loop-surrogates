"""E8 observation-only least-squares action reference and design projections.

This is the single authority for kappa_LS. It never receives plant dynamics,
controller outcomes, clean targets, or a true response matrix. Callers must use
observed training targets and the single already sealed Khat and primary LR gain.
"""

import numpy as np

SCHEMA = "e8-kappa-ls-v1"

def _invalid(reason, **extra):
    return {"schema": SCHEMA, "information_source": "free", "status": "undefined",
            "reason": str(reason), "value": None, "kappa_LS__free": None,
            "finite_count": 0, **extra}

def fit_ls_response(q, a, y):
    """Fit observed y=[q,a] coefficient, with every state column, no intercept.

    A rank-deficient state matrix alone does not make B unidentifiable. Require
    full action rank after projecting actions off all state columns; measure its
    numerical rank against the scale of the original design matrix, so roundoff
    in exactly policy-collinear actions cannot create spurious identifiability.
    This check only labels validity; it does not modify the least-squares fit.
    """
    q, a, y = (np.asarray(v, dtype=np.float64) for v in (q, a, y))
    if (q.ndim != 2 or a.ndim != 2 or y.ndim != 2 or len(q) == 0
            or len(a) != len(q) or len(y) != len(q) or min(q.shape[1], a.shape[1], y.shape[1]) == 0):
        raise ValueError("Need matching nonempty observed state/action/next-state matrices")
    if not all(np.isfinite(v).all() for v in (q, a, y)):
        return _invalid("Observed least-squares inputs contain nonfinite entries")
    x = np.concatenate((q, a), axis=1)
    coefficient, residuals, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    action_fit, _, q_rank, _ = np.linalg.lstsq(q, a, rcond=None)
    residual_action = a - q @ action_fit
    action_singular = np.linalg.svd(residual_action, compute_uv=False)
    cutoff = float(max(x.shape) * np.finfo(np.float64).eps * singular[0])
    action_rank = int(np.sum(action_singular > cutoff))
    ahat, bhat = coefficient[:q.shape[1]].T, coefficient[q.shape[1]:].T
    from pde_control.records import digest

    result = {
        "schema": "e8-ls-action-reference-v1", "information_source": "free",
        "status": "complete", "reason": None,
        "fit": "all-state-mode [q,a] -> observed y; no intercept; numpy.linalg.lstsq rcond=None",
        "n_rows": len(q), "n_state_modes": q.shape[1], "n_actions": a.shape[1],
        "n_output_modes": y.shape[1], "rank": int(rank), "n_columns": x.shape[1],
        "q_rank": int(q_rank), "residual_action_rank": action_rank,
        "singular_values": singular.tolist(), "residual_action_singular_values": action_singular.tolist(),
        "identifiability_cutoff": cutoff,
        "identifiability_definition": "rank(a - q @ lstsq(q,a)) = n_actions using original design singular scale",
        "Ahat": ahat.tolist(), "Bhat": bhat.tolist(), "Bhat_sha256": digest(bhat),
        "lstsq_residual_sum_squares": residuals.tolist(),
    }
    if action_rank != a.shape[1]:
        result.update(status="undefined", reason="Action response not identifiable separately from all state modes")
    elif not np.isfinite(coefficient).all():
        result.update(status="undefined", reason="Least-squares coefficient is nonfinite")
    return result
