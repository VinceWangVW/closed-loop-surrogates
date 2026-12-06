"""Transport canonical E5 design arrays without host-side numerical reconstruction."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pde_control import control

from pde_control.platform import Platform
from pde_control.records import file_hash, read_json

SCHEMA = "e5-canonical-design-arrays-v1"

BASE_FIELDS = ("phi", "gamma", "k_old", "sigma0", "Q", "R", "S", "x", "k_star", "k_lr", "J_star", "J_old")
SHAPES = {
    "phi": (64, 64), "gamma": (64, 3), "k_old": (3, 64), "sigma0": (64, 64),
    "Q": (64, 64), "R": (3, 3), "S": (64, 64), "x": (64,),
    "k_star": (3, 64), "k_lr": (3, 64), "J_star": (), "J_old": (),
    "base_design_initial": (256, 64), "strong_design_initial": (256, 64),
    "evaluation_initial": (256, 64),
}

@dataclass(frozen=True)
class CanonicalArrays:
    arrays: dict
    manifest_sha256: str
    arrays_sha256: str
    provenance: dict

    def base_platform(self):
        values = {name: self.arrays[name] for name in BASE_FIELDS}
        for name in ("J_star", "J_old"):
            values[name] = float(values[name])
        return Platform(**values)


def load_canonical_arrays(manifest_path, *, manifest_sha256):
    """Verify manifest and NPZ bytes, then verify each dtype, shape and array digest."""
    manifest_path = Path(manifest_path)
    if file_hash(manifest_path) != manifest_sha256:
        raise ValueError("Canonical design manifest digest differs")
    manifest = read_json(manifest_path)
    if manifest["schema_version"] != SCHEMA:
        raise ValueError("Unsupported canonical design array schema")
    name = manifest["array_file"]
    if Path(name).name != name or Path(name).suffix != ".npz":
        raise ValueError("Canonical design arrays must be adjacent to the manifest")
    path = manifest_path.with_name(name)
    arrays_hash = file_hash(path)
    if arrays_hash != manifest["array_file_sha256"]:
        raise ValueError("Canonical design NPZ digest differs")
    with np.load(path, allow_pickle=False) as npz:
        if set(npz.files) != set(SHAPES) or set(manifest["arrays"]) != set(SHAPES):
            raise ValueError("Canonical design archive field set differs")
        arrays = {}
        for field, shape in SHAPES.items():
            value = npz[field]
            digest = manifest["arrays"][field]["sha256"]
            if (value.shape != shape or value.dtype != np.dtype("<f8") or not np.isfinite(value).all()
                    or digest != control.array_digest(value)):
                raise ValueError(f"Canonical design array does not match its digest: {field}")
            value.setflags(write=False)
            arrays[field] = value
    return CanonicalArrays(arrays, manifest_sha256, arrays_hash, manifest["source_sha256"])
