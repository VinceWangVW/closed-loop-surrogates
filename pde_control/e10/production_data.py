"""Registered E10 datasets shared by paired backbones and intervention arms."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pde_control.e5.l3.data import _save_dataset
from pde_control.platform import Dataset
from pde_control.records import file_hash, read_json, write_json
from pde_control.release.runtime import bundle_transaction as exclusive

from .experiment_c import (POLLUTION_ARMS, continuous_holdout_blocks, extend_log_budget, history_rows,
                           paired_history, pool_mixture)
from .ledger import utcnow
from .platforms.sampling import sample

@dataclass(frozen=True)
class Splits:
    train: Dataset
    validation: Dataset
    log: Dataset
    paths: tuple | None = None

def pin(path):
    return {"path": str(path), "sha256": file_hash(path)}

def verify(item):
    path = Path(item["path"])
    if file_hash(path) != item["sha256"]:
        raise ValueError(f"Sealed artifact changed: {path}")
    return path

def load_bundle(path, context):
    record = read_json(context.scoped_path(path))
    if record.get("schema") != "e10-production-data-bundle-v1" or record.get("release") != context.release:
        raise ValueError("Data bundle is outside the active registration or rehearsal")
    splits = {}
    for name, row in record["datasets"].items():
        raw = verify(row)
        context.scoped_path(raw)
        with np.load(raw, allow_pickle=False) as arrays:
            data = Dataset(*(arrays[k] for k in ("q", "a", "y", "y_clean")),
                           row["sigma"], row["seed"], row["n_paths"], row["steps"])
        if data.fingerprint() != row["fingerprint"]:
            raise ValueError(f"Data bundle fingerprint changed: {raw}")
        splits[name] = data
    paths = record["validation_paths"]
    return record, Splits(**splits, paths=None if paths is None else tuple(np.asarray(p) for p in paths))

def create_bundle(context, destination, identity, metadata, build):
    """Persist partitioned bytes once, before any model design uses them."""
    destination = context.scoped_path(destination)
    expected = {"schema": "e10-production-data-bundle-v1", "release": context.release,
                "identity": identity, "metadata": metadata}
    with exclusive(destination.with_suffix(".lock")):
        if destination.exists():
            status, _ = load_bundle(destination, context)
            if any(status[key] != value for key, value in expected.items()):
                raise ValueError("Existing dataset identity or generation inputs differ")
            return status
        splits, lineage = build()
        datasets = {}
        for name in ("train", "validation", "log"):
            data = getattr(splits, name)
            if not all(np.isfinite(value).all() for value in (data.q, data.a, data.y, data.y_clean)):
                raise ValueError(f"{identity} contains nonfinite {name} transitions")
            data_path = destination.with_name(name + ".npz")
            _save_dataset(data_path, data)
            datasets[name] = {**pin(data_path), "seed": data.seed, "sigma": data.sigma,
                              "n_paths": data.n_paths, "steps": data.steps, "rows": len(data.q),
                              "fingerprint": data.fingerprint()}
        record = {**expected, "created_at_utc": utcnow(), "datasets": datasets,
                  "validation_paths": splits.paths, "lineage": lineage}
        write_json(destination, record)
        return record

def natural(context, plant, output, *, tier, sigma, index, kind):
    identity = f"data/A/{plant.platform_id}/{tier}/{index:02}"
    metadata = {"experiment": "A", "platform": plant.platform_id, "tier": tier,
                "index": index, "sigma": sigma, "kind": kind}

    def build():
        train = sample(plant, kind, sigma, context.seed(identity, "train"), count=context.train_rows)
        valid = sample(plant, kind, sigma, context.seed(identity, "validation"), count=context.validation_rows)
        if kind == "LOG":
            log = valid
        else:
            log_seed = (context.seed(f"data/A/{plant.platform_id}/LOG{tier[-1]}/{index:02}", "validation")
                        if kind == "EP" else context.seed(identity, "log"))
            log = sample(plant, "LOG", sigma, log_seed, count=context.validation_rows)
        return Splits(train, valid, log), {}

    return create_bundle(context, output, identity, metadata, build)

def intervention(context, plant, output, *, arm, dose, index, sigma, log_source=None, ep_source=None):
    identity = f"data/C/{plant.platform_id}/{index:02}/{arm}/{dose if dose is not None else 'none'}"
    metadata = {"experiment": "C", "platform": plant.platform_id, "index": index,
                "arm": arm, "dose": dose, "sigma": sigma,
                "log": pin(log_source) if log_source else None, "ep": pin(ep_source) if ep_source else None}

    def build():
        if arm in POLLUTION_ARMS:
            # Paired shocks, processes and row draws across arms within a cluster.
            shared = f"data/C/{plant.platform_id}/{index:02}/pollution"
            source = context.seed(shared, "continuous-train")
            validation_seed = context.seed(shared, "continuous-validation")
            selection = context.seed(shared, "observed-row-order")
            history, events = paired_history(plant, sigma, source, count=2 * context.train_rows,
                                             shocks=arm != "clean")
            train, rows, details = history_rows(history, arm=arm, seed=selection, count=context.train_rows)
            holdout, holdout_events = paired_history(plant, sigma, validation_seed,
                                                      count=context.validation_rows, shocks=False)
            valid = continuous_holdout_blocks(holdout)
            return Splits(train, valid, valid), {"source": source, "selection_seed": selection,
                                                "observed_rows": rows, "event_rows_truth": events,
                                                "holdout_event_rows_truth": holdout_events,
                                                "filter_information": details}
        log_record, log = load_bundle(log_source, context)
        expected = (plant.platform_id, index, sigma, "LOG")
        if tuple(log_record["metadata"][k] for k in ("platform", "index", "sigma", "kind")) != expected:
            raise ValueError("C requires the matching experiment A LOG pool")
        if arm == "double_budget":
            extension = sample(plant, "LOG", sigma, context.seed(identity, "extra-log"), count=len(log.train.q))
            train = extend_log_budget(log.train, extension, seed=context.seed(identity, "budget-id"))
            return Splits(train, log.validation, log.log), {"extra_seed": extension.seed}
        if arm != "dose" or dose not in (.1, .3):
            raise ValueError("The intermediate mixtures are .1/.3; dose 0 and 1 reuse A")
        ep_record, ep = load_bundle(ep_source, context)
        if tuple(ep_record["metadata"][k] for k in ("platform", "index", "sigma", "kind")) != (*expected[:3], "EP"):
            raise ValueError("C requires the matched untouched EP pool")
        paired = f"data/C/{plant.platform_id}/{index:02}/dose"
        train = pool_mixture(log.train, ep.train, dose, count=context.train_rows, seed=context.seed(paired, "train"))
        val = pool_mixture(log.validation, ep.validation, dose, count=context.validation_rows,
                           seed=context.seed(paired, "validation"))
        return Splits(train.data, val.data, log.log, val.paths), {"train_source_paths": train.source_paths,
                                                                   "validation_source_paths": val.source_paths}

    return create_bundle(context, output, identity, metadata, build)
