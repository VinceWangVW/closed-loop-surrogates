"""F1: log-estimated action-response consistency with trajectory uncertainty.

This module accepts only the narrow ObservedLog type and a surrogate callable.
State nuisance terms include all logged state coordinates and an intercept.
Column scaling and SVD least squares avoid an arbitrary physical-unit ridge.
"""
from __future__ import annotations

import numpy as np

def _fit(x, y, rcond=1e-10):
    scale = np.sqrt(np.mean(np.square(x), axis=0))
    scale = np.where(scale > 1e-30, scale, 1.0)
    coefficients, _, rank, singular = np.linalg.lstsq(x/scale, y, rcond=rcond)
    return coefficients/scale[:, None], int(rank), singular

def _slopes(q, delta, observed, prediction):
    state_design = np.column_stack((q, np.ones(len(q))))
    # Frisch-Waugh-Lovell residualization makes the nuisance specification
    # explicit. The fitted old policy is estimated, never the generator K_old.
    state_fit, _, _ = _fit(state_design, np.column_stack((delta, observed, prediction)))
    residual = np.column_stack((delta, observed, prediction))-state_design @ state_fit
    n_action, n_output = delta.shape[1], observed.shape[1]
    action = residual[:, :n_action]
    output = residual[:, n_action:]
    fit, rank, singular = _fit(action, output)
    data_slope, model_slope = fit[:, :n_output].T, fit[:, n_output:].T
    denom = float(np.sum(np.square(data_slope)))
    if rank < n_action or denom <= 1e-30:
        return None, "unidentified_action_response"
    projection = float(np.sum(model_slope*data_slope)/denom)
    relative_difference = float(np.linalg.norm(model_slope-data_slope)/np.sqrt(denom))
    return {"projection": projection, "relative_difference": relative_difference,
            "data_slope_norm": float(np.sqrt(denom)), "model_slope_norm": float(np.linalg.norm(model_slope)),
            "action_residual_rank": rank,
            "action_condition": float(singular[0]/singular[-1]) if singular[-1] > 0 else None}, "complete"
