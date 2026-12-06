"""Evaluate the experiment B exact-model anchor and check its batched route."""

import torch

from pde_control.e10.controllers import MPC, MPCBatch

class AnchorGroup:
    """MPC trajectory groups, each with its own fixed bank and warm start."""

    def __init__(self, exact, plant, terminal, spec, seeds, *, device, protected):
        self.batch = MPCBatch([exact] * len(seeds), plant, terminal, spec=spec,
                              seeds=seeds, device=device, protected=protected)

    def reset(self):
        self.batch.reset()

    def __call__(self, q):
        group = q.reshape(self.batch.models, -1, q.shape[-1])
        return self.batch.step(group).cpu().double().numpy().reshape(len(q), -1)

def anchor_policy(plant, terminal, spec, seed, *, device, protected=True, route="serial"):
    """One exact-model anchor per platform, using the archived reference seed."""
    exact = plant.differentiable(device=device, dtype=getattr(torch, spec.dtype))
    if route == "serial":
        return MPC(exact, plant, terminal, spec=spec, seed=seed, device=device, protected=protected)
    if route == "batched":
        return AnchorGroup(exact, plant, terminal, spec, [seed], device=device, protected=protected)
    raise ValueError("Unknown exact-anchor route")
