"""E10 protocol v1 quantities shared by workers and analysis."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

NEAR_LIMIT = .064
HARM_LIMIT = 1.01
DESIGN_SUCCESS = frozenset({"complete", "planned_prefix"})

def draft_seed(namespace: str, identity: str, stream: str) -> int:
    """Generate only stage-0, pilot and workflow-rehearsal random streams."""
    if namespace not in {"stage0", "pilot", "rehearsal"}:
        raise ValueError("Production seed generation belongs to the registered stage-2 workflow")
    if not identity or not stream or "\x00" in identity or "\x00" in stream:
        raise ValueError("Seed identity and stream must be nonempty")
    payload = f"{namespace}\0{identity}\0{stream}".encode()
    raw = hashlib.blake2b(payload, person=b"pde-e10-stage1", digest_size=8).digest()
    role = {"stage0": 1, "pilot": 2, "rehearsal": 3}[namespace]
    return (10 << 58) | (role << 56) | (int.from_bytes(raw, "big") & ((1 << 56) - 1))

@dataclass(frozen=True)
class Outcome:
    loss: float | None
    ruler_b: str | None
    fixed_loss_near: bool | None
    harmful: bool | None
    reference_valid: bool
    improvement_space: float | None

def outcome(cost: float | None, old: float, reference: float, *,
            diverged: bool, lr_public: bool = False) -> Outcome:
    """Classify the endpoint, without treating missing jobs as divergences."""
    if not math.isfinite(old) or old <= 0:
        raise ValueError("A finite positive baseline cost is required")
    valid = math.isfinite(reference) and 0 < reference < old
    space = (old - reference) / reference if math.isfinite(reference) and reference > 0 else None
    if diverged:
        return Outcome(2.0, "harmful", False, True, valid, space)
    if cost is None or not math.isfinite(cost):
        return Outcome(None, None, None, None, valid, space)
    if cost < 0:
        raise ValueError("Expected a nonnegative quadratic cost")
    loss = min((cost - reference) / (old - reference), 2.0) if valid else None
    harmful = cost > HARM_LIMIT * old
    near = valid and cost / reference - 1 <= NEAR_LIMIT
    if harmful:
        tier = "harmful"
    elif near and not lr_public:
        tier = "near_optimal"
    elif abs(cost - old) <= .01 * old:
        tier = "old_policy_tie"
    else:
        tier = "safe_suboptimal"
    return Outcome(loss, tier, loss <= .1 if loss is not None else None, harmful, valid, space)

def three_regions(label: str | None) -> int | None:
    return {"harmful": 0, "safe_suboptimal": 1, "old_policy_tie": 1,
            "near_optimal": 2, None: None}[label]

def gain_design_failed(design: dict) -> bool:
    gain = design.get("gain")
    return (design.get("status") not in DESIGN_SUCCESS or gain is None
            or not np.isfinite(gain).all())

def fallback_outcome(old: float, reference: float) -> Outcome:
    """A scientific design failure retains the old policy on the deployment scale."""
    ordinary = outcome(old, old, reference, diverged=False, lr_public=True)
    return Outcome(1.0, "old_policy_tie", False,
                   False, ordinary.reference_valid, ordinary.improvement_space)

def approved(current: float | None, cutoff: float, *, status: str = "complete",
             direction: str = "larger") -> bool:
    """E10 rule: every undefined reading retains the old controller."""
    if direction not in {"larger", "smaller"}:
        raise ValueError("Unknown reading direction")
    if status != "complete" or current is None or not math.isfinite(current):
        return False
    return current < cutoff if direction == "larger" else current > cutoff

def c_score(c: float, *, overrun: bool, upper: float = 1.5) -> float:
    if not math.isfinite(c) or upper <= 1:
        raise ValueError("Require finite c and a truncation ceiling above one")
    return -abs(math.log(max(c, .01))) if overrun else min(max(c, 0.), upper)
