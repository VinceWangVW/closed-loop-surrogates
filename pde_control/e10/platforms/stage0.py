"""Scientific phases for the unified E10 platform admission and data checks."""

def _rollout_record(output):
    return {
        "cost_truth": output.cost,
        "per_initial_cost_truth": output.per_initial_cost,
        "diverged_truth": output.diverged,
        "diverged_count_truth": int(output.diverged_rows.sum()),
        "per_initial_diverged_truth": output.diverged_rows,
        "per_initial_physical_crossing_truth": output.physical_crossing_rows,
        "per_initial_unresolved_truth": output.integration_failure_rows,
        "nonfinite_online_solve_truth": output.design_failed,
        "per_initial_nonfinite_online_solve_truth": output.design_failure_rows,
        "refinement_truth": output.refinement,
    }
