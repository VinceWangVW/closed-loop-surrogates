"""Whole-state graph/response interventions (truth) in experiment B."""
from __future__ import annotations

import numpy as np

ARMS = ("natural", "repair_response", "repair_state", "full", "dose")
DOSES = (.05, .2, .5)

def select_clusters(rows):
    """Prespecified early low-to-high LOG selection for one platform/backbone."""
    eligible = sorted(
        (r for r in rows if r["data_config"] == "LOG" and float(r["sigma"]) > 0),
        key=lambda r: (float(r["sigma"]), int(r["seed_index"])),
    )
    if len({r["cluster_id"] for r in eligible}) != len(eligible):
        raise ValueError("The selector expects one natural model per cluster")
    harmful = [r for r in eligible if r["ruler_b"] == "harmful"]
    safe = [r for r in eligible if r["ruler_b"] == "safe_suboptimal"]
    tie = [r for r in eligible if r["ruler_b"] == "old_policy_tie"]
    selected = harmful[:4] + (safe + tie)[:4]
    selected += [r for r in harmful[4:] + (safe + tie)[4:] if r not in selected][:8 - len(selected)]
    return sorted(selected, key=lambda r: (float(r["sigma"]), int(r["seed_index"])))

def construct(proxy, step, old_gain, *, arm, dose=None):
    """Return a differentiable NumPy or Torch map with graph/response replaced."""
    if arm not in ARMS or (arm == "dose") != (dose is not None):
        raise ValueError("Unknown or inconsistent mechanism arm")
    if dose is not None and dose not in (*DOSES, 1.5):
        raise ValueError("Response dose outside the E10 plan")
    if arm == "natural":
        return proxy
    if arm == "full":
        return step

    def forward(q, a):
        import torch
        is_tensor = isinstance(q, torch.Tensor)
        centre = (torch.as_tensor(old_gain, dtype=q.dtype, device=q.device)
                  if is_tensor else np.asarray(old_gain))
        u0 = q @ centre.T
        graph = proxy(q, u0)
        truth = step(q, u0)
        if arm == "repair_response":
            return graph + (step(q, a) - truth)
        response = proxy(q, a) - graph
        if arm == "repair_state":
            return truth + response
        true_response = step(q, a) - truth
        def dot(x, y):
            return (x * y).sum(-1)[..., None]
        norm2 = dot(true_response, true_response)
        if is_tensor:
            denominator = torch.where(norm2 > 0, norm2, torch.ones_like(norm2))
        else:
            denominator = np.where(norm2 > 0, norm2, 1.)
        # A zero truth direction leaves the complete natural response intact.
        return graph + response + (dose - dot(response, true_response) / denominator) * true_response

    return forward
