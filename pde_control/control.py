"""Controllers and exact outcome measurement for the v13 P-RD Pilot."""

from hashlib import sha256

import numpy as np

def array_digest(value):
    """Hash dimensions, dtype, and C-order bytes."""
    value = np.ascontiguousarray(value)
    shape_dtype = str((value.shape, value.dtype.str)).encode("ascii")
    return sha256(shape_dtype + value.tobytes()).hexdigest()
