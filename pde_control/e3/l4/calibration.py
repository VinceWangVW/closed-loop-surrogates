"""Central W4 beta/solver calibration, with a bounded implementation pilot."""

import hashlib

import numpy as np

def seed_for(role):
    identity = f"e3/W4/exploration/{role}"
    return int.from_bytes(hashlib.blake2b(identity.encode(), digest_size=16).digest(), "big")

def calibration_sample(base, count):
    rng = np.random.default_rng(seed_for("beta-calibration"))
    states = rng.standard_normal((count, 64)) * np.sqrt(base.sigma0.diagonal())
    rng = np.random.default_rng(seed_for("calibration-directions"))
    direction = rng.standard_normal((count, 3))
    return states, direction / np.linalg.norm(direction, axis=1, keepdims=True)
