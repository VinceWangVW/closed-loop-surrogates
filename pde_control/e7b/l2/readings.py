"""Observation-only, two-pass all-mode linear residual jump measurements.

This module never loads a plant, clean targets, event labels, or controller
outcomes. It is shared read-only with W1 as an exploratory measurement.
"""

import numpy as np

DEFAULT_K = 6.0
HUBER_SCALE_MULTIPLIER = 3.0

def _summary(norms, k, floor):
    median = float(np.median(norms))
    mad = float(np.median(np.abs(norms - median)))
    scale = max(1.4826 * mad, floor)
    threshold = median + k * scale
    return median, mad, scale, threshold

def observed_jump_readings(q, a, y, *, k=DEFAULT_K, return_arrays=False):
    """Fit [q,a]→y without intercept twice; return final labels on all rows.

    The refit removes first-pass marked rows. The second threshold's median and
    MAD use refit-retained rows, preventing events from inflating its scale.
    All arrays are observed modal coordinates. Array return is opt-in and is
    not part of the JSON record. Pearson kurtosis uses the population moments.
    """
    q, a, y = (np.asarray(value, dtype=np.float64) for value in (q, a, y))
    if (q.ndim != 2 or y.shape != q.shape or a.ndim != 2 or len(a) != len(q)
            or len(q) < 2 or not all(np.isfinite(v).all() for v in (q, a, y))
            or not np.isfinite(k) or k <= 0):
        raise ValueError("Expected matching finite observed matrices and positive k")
    x = np.concatenate((q, a), axis=1)
    floor = float(np.finfo(np.float64).eps * max(1., np.max(np.linalg.norm(y, axis=1))))
    coefficient, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    norms1 = np.linalg.norm(y - x @ coefficient, axis=1)
    _, _, _, threshold1 = _summary(norms1, k, floor)
    first = norms1 > threshold1
    keep = ~first
    if not keep.any():
        raise ValueError("Jump refit has no retained observations")
    coefficient, _, rank2, _ = np.linalg.lstsq(x[keep], y[keep], rcond=None)
    norms = np.linalg.norm(y - x @ coefficient, axis=1)
    median, mad, scale, threshold = _summary(norms[keep], k, floor)
    marked = norms > threshold
    whole_median = float(np.median(norms))
    centered = norms - float(norms.mean())
    variance = float(np.mean(centered**2))
    kurtosis = float(np.mean(centered**4) / variance**2) if variance > 0 else None
    record = {
        "schema": "e7b-w2-observed-jumps-v1", "information": "free", "status": "complete",
        "fit": "all-modal [q,a]→y; no intercept; numpy.linalg.lstsq rcond=None",
        "passes": 2, "scale_population": "first-pass retained rows after refit",
        "k__free": float(k), "n_rows__free": len(q), "n_marked__free": int(marked.sum()),
        "marked_fraction__free": float(marked.mean()), "threshold__free": threshold,
        "residual_median__free": median, "residual_mad__free": mad,
        "residual_scale__free": scale, "scale_floor__free": floor,
        "residual_kurtosis__free": kurtosis,
        "residual_max_to_median__free": float(norms.max() / max(whole_median, floor)),
        "first_pass_n_marked__free": int(first.sum()), "first_pass_threshold__free": threshold1,
        "first_pass_rank__free": int(rank), "refit_rank__free": int(rank2),
        "huber_delta__free": HUBER_SCALE_MULTIPLIER * scale,
    }
    if return_arrays:
        return record, {"residual_norms": norms, "marked": marked,
                        "coefficient": coefficient, "first_pass_marked": first}
    return record
