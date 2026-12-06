"""Optional matched-cohort DPC optimization before the per-unit ledger readout."""

from dataclasses import asdict

import numpy as np

from pde_control.records import read_json, serializable, write_json

from .controllers import design_dpc
from .production_data import pin
from .production_science import PESSIMISTIC

def design_group(sciences, method, *, checkpoint, binding):
    """Return the same per-unit design records as the sequential DPC route."""
    if method not in {"DPC", *PESSIMISTIC} or not 2 <= len(sciences) <= 8:
        raise ValueError("Batch sealing needs 2–8 units of one DPC method")
    first = sciences[0]
    shape = first.metadata["platform"], first.metadata["architecture"], first.device, asdict(first.spec)
    if any((s.metadata["platform"], s.metadata["architecture"], s.device, asdict(s.spec)) != shape
           or s.anchor or not np.array_equal(s.terminal, first.terminal)
           for s in sciences):
        raise ValueError("Batch sealing requires the same platform, backbone and optimization protocol")
    pessimistic = method in PESSIMISTIC
    active = [s for s in sciences if s.available and (not pessimistic or len(s.usable_members) == 5)]
    records = {s.identity: {"status": "training_nonfinite", "gain": None} for s in sciences}
    if not active:
        return records
    options = {}
    weight = None
    if pessimistic:
        scale = {"PESS_LOW": .25, "PESS": 1., "PESS_HIGH": 4.}[method]
        weight = first.context.config["lambda"] * scale
        options = {"ensemble": [s.members for s in active], "weights": [weight] * len(active),
                   "next_state_rms": [s.next_rms for s in active]}
    seeds = [s.context.seed(s.identity, "dpc-optimization") for s in active]
    results = design_dpc([s.proxy for s in active], first.plant, first.initials, first.terminal, spec=first.spec,
                         seeds=seeds,
                         device=first.device, checkpoint=checkpoint, checkpoint_interval=480., binding=binding, **options)
    for s, seed, result in zip(active, seeds, results):
        records[s.identity] = {**result, "optimization_seed": seed, "penalty_weight": weight}
    return records

def presealed_design(directory, method, binding, fit):
    """Load only a preseal written for this exact model, data and method."""
    path = directory / "preseals" / f"{method.lower()}.json"
    if not path.is_file():
        return None
    row = read_json(path)
    if (row.get("schema") != "e10-model-batch-preseal-v1" or row["method"] != method
            or row["binding"] != binding or row["fit"] != fit):
        raise ValueError(f"Exact unit inputs differ from batched preseal: {path}")
    return {"design": row["design"], "preseal": pin(path)}

def persist_preseal(science, method, fit, binding, design, group_id):
    path = science.directory / "preseals" / f"{method.lower()}.json"
    value = serializable({"schema": "e10-model-batch-preseal-v1", "method": method,
                          "identity": science.identity, "group": group_id, "fit": fit,
                          "binding": binding, "design": design})
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing preseal does not match the resumed batch assignment: {path}")
    else:
        write_json(path, value)
    return pin(path)
