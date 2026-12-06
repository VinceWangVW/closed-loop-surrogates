"""E5's unique logged gain and the pre-controller archives."""

from pde_control.e4.l2.readings import DEFINITIONS as E4_DEFINITIONS

D2_SELECTED = "abs_log_cost_ratio_50"

DEFINITIONS = {
    "Khat": "One physical [3,64] gain per model. The checkpoint internal gain if present; "
            "otherwise E3 eight-mode training-action LS without intercept, zero-padded.",
    "D0": {
        "source": E4_DEFINITIONS["D0"]["source"],
        "validation_slopes": E4_DEFINITIONS["D0"]["validation_slopes"],
        "bootstrap": E4_DEFINITIONS["D0"]["bootstrap"],
        "E5_center": "same archived Khat before frozen full-state plus intercept FWL "
                     "residualization; the change of linear center cancels in FWL",
        "sampling_units": "validation trajectories for LOG; individual transitions for STD/LAD",
    },
    "D1": {
        **E4_DEFINITIONS["D1"],
        "old_policy": "the same archived Khat",
        "lr": "the log-derived primary LR design recorded by the model's completed LR task",
    },
    "D2": {
        **E4_DEFINITIONS["D2"],
        "old_policy": "the same archived Khat",
        "selected": D2_SELECTED,
        "role": "diagnostic only",
    },
    "D_cov": {
        "numerator": "sqrt(mean(||(K_LR-Khat) q||^2)) over common design initials",
        "denominator": "sqrt(mean(||a-Khat q||^2)) over the largest training state norm quartile",
        "quartile": "ascending stable sort by state norm; fourth of four numpy.array_split groups",
        "per_actuator": "both RMS terms and their ratio with the same grouping, component by component",
        "invalid": "no LR fit or undefined gain; denominator below 1e-10; any nonfinite value",
    },
    "large_state_coverage": "Fraction of training states with Euclidean norm at least half "
                            "the RMS Euclidean norm of the common design initials.",
}
