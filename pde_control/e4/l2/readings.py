"""Log-only readings shared by E4 L2, L3 and L4."""

from pde_control.e3.l2.predictor import DEFINITIONS as E3_DEFINITIONS

DEFINITIONS = {
    "D0": {
        "source": "E2 frozen F1, use relative discrepancy, retaining bootstrap abstentions as invalid",
        "training_old_policy": "all state coordinates with intercept, column-scaled least squares",
        "validation_slopes": "residualized on all state coordinates and intercept, compare log and model",
        "bootstrap": {"replicates": 200, "seed": 440401, "min_fraction": .9, "max_projection_se": .25},
    },
    "D1": {
        "source": "E3 frozen relative_increment",
        "definition": E3_DEFINITIONS["relative_increment"],
        "horizon": 50,
        "old_policy": "log-only fit of first 8 state coordinates without intercept",
        "mean_action_slope": "exact action JVP at K_old_logged q averaged over all training states",
        "terminal": "same observed/log-fitted DPC terminal used by the caller",
    },
    "D2": {
        "old_policy": "same eight-mode no-intercept training fit as D1",
        "log": "held-out validation; all paths start once at their recorded q at step 0",
        "feedback": "K_old_logged q_proxy + (a_log - K_old_logged q_log), at each logged step",
        "trajectory_error": "relative RMS over all predicted next states through h=10 and h=50",
        "cost_ratio": "abs(log(sum(proxy state and action stage costs)/sum(log state and action stage costs))) over first 50 steps, no terminal",
        "graph_radius": "p90 of radii of exact d/dq model(q,K_old_logged q) at a deterministic 8x8 held-out path/time grid, evenly spaced integer indices including endpoints; no excitation in Jacobian; linear quantile",
        "nonfinite": "Invalid when the candidate's own required rollout or derivative is nonfinite",
    },
    "baselines": {
        "one_step_error": "E2 B1 increment-normalized error on held-out log",
        "rollout_error": "E2 B2 relative RMS on held-out log, nonoverlapping observed-start blocks and observed actions",
        "prespecified_direction": "rollout_50_small_high_risk is negative raw B2_h50 (E2)",
        "other_direction": "rollout_50_large_high_risk is raw B2_h50",
    },
}
