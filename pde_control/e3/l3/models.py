"""E3 surrogate construction with the final E2 initialization conventions."""

from pde_control import models as base
from pde_control.e2.l3.extensions.constant_dev import ConstantDeviation
from pde_control.e2.l3.variants import build_variant

def build_model(S, scale, *, structure, init_seed, deviation=None):
    """Construct a CPU float64 modal model. Actions are in physical units."""
    if isinstance(scale, dict):
        scale = base.Scale(**scale)
    if structure == "natural":
        return base._build_model(
            S, scale, {"architecture": "deeponet", "width": 128, "seed": init_seed},
        )
    if structure == "V-aff0-dev":
        reference = build_variant(S, scale, variant="V-aff0", init_seed=init_seed)
        return ConstantDeviation(reference, deviation)
    return build_variant(S, scale, variant=structure, init_seed=init_seed, deviation=deviation)
