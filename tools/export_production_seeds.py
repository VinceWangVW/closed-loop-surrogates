"""Export public seed identities from the one-dimensional production records.

The receipt is consulted wherever the production trace stores the actual value.
Model initialization and shuffle values follow the immutable fit API for units
whose fit contract was recorded, independently of locally available weights.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pde_control.release.seeds import e10_seed, e11_seed


def read(path):
    return json.loads(path.read_bytes())


def row(identity, label, seed, source, *, derived=None):
    if derived is not None and seed != derived:
        raise ValueError(f"Seed differs from immutable identity: {identity} / {label}")
    return {"unit_id": identity, "stream": label, "seed": str(seed), "evidence": source}


def fit_rows(identity, derive, members, *, directory, deployment=None, ensemble=None):
    import torch

    for i in range(members):
        stream = f"model-init/{i}"
        expected = derive(identity, stream)
        root = deployment if i == 0 else ensemble
        checkpoint = root / directory / f"member{i}.pt" if root else None
        if checkpoint is not None and checkpoint.is_file():
            data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            yield row(identity, stream, data["seed"], "archived model metadata", derived=expected)
        else:
            yield row(identity, stream, expected, "registered fit stream")
    stream = "shared-model-shuffle"
    yield row(identity, stream, derive(identity, stream), "registered fit stream")


def bundles(source, cohort, prefix, derive):
    directory = source / ("runs/e10/production/data/A" if cohort == "e10" else "runs/e11/oned/production/data/A")
    for path in sorted(directory.rglob("bundle.json")):
        bundle = read(path)
        identity = f"{prefix}/{bundle['identity']}"
        data = bundle["datasets"]
        for split in ("train", "validation"):
            yield row(identity, split, data[split]["seed"], "dataset bundle",
                      derived=derive(identity, split))
        meta = bundle["metadata"]
        if meta["tier"].startswith("EP"):
            source_id = f"{prefix}/data/A/{meta['platform']}/LOG{meta['tier'][-1]}/{meta['index']:02}"
        else:
            source_id = identity
        yield row(identity, "log (uses validation of matching LOG)", data["log"]["seed"], "dataset bundle",
                  derived=derive(source_id, "validation"))


def e10_rows(source, deployment=None, ensemble=None, records=None):
    prefix = "e10/production"
    yield from bundles(source, "e10", prefix, e10_seed)
    base = source / "runs/e10/production"
    c_source = records / "runs/e10/production/data/C" if records else base / "data/C"
    for path in sorted(c_source.rglob("bundle.json")):
        packet = read(path)
        identity = f"{prefix}/{packet['identity']}"
        meta = packet["metadata"]
        for field, entry in packet["datasets"].items():
            yield row(identity, f"dataset/{field}", entry["seed"], "intervention dataset bundle")
        family = f"{prefix}/data/C/{meta['platform']}/{meta['index']:02}"
        lineage = packet["lineage"]
        if meta["arm"] in {"clean", "polluted", "filtered"} or "source" in lineage:
            shared = family + "/pollution"
            for label, observed in (
                ("continuous-train", lineage["source"]),
                ("observed-row-order", lineage["selection_seed"]),
                ("continuous-validation", packet["datasets"]["validation"]["seed"]),
            ):
                yield row(shared, label, observed, "intervention lineage", derived=e10_seed(shared, label))
        elif meta["arm"] == "double_budget":
            yield row(identity, "extra-log", lineage["extra_seed"], "intervention lineage",
                      derived=e10_seed(identity, "extra-log"))
            yield row(identity, "budget-id", packet["datasets"]["train"]["seed"], "intervention dataset bundle",
                      derived=e10_seed(identity, "budget-id"))
        elif meta["arm"] == "dose":
            shared = family + "/dose"
            for split in ("train", "validation"):
                yield row(shared, split, packet["datasets"][split]["seed"], "intervention dataset bundle",
                          derived=e10_seed(shared, split))
    for path in sorted((base / "units").rglob("receipt_primary.json")):
        receipt = read(path)
        if receipt.get("schema") != "e10-registered-primary-unit-v1":
            continue
        meta = receipt["metadata"]
        identity = meta["identity"]
        if receipt["fit"] is not None:
            n = 5 if meta["experiment"] == "A" and not meta.get("ensemble_omitted_by_lease") else 1
            yield from fit_rows(identity, e10_seed, n, directory=path.parent.relative_to(source),
                                deployment=deployment, ensemble=ensemble)
        emitted = set()
        for event in receipt["events"]:
            method = event["method"]
            if event["kind"] == "seal":
                design = event["payload"]["design"]
                if "optimization_seed" in design and "dpc-optimization" not in emitted:
                    seed = design["optimization_seed"]
                    yield row(identity, "dpc-optimization", seed, "sealed control design",
                              derived=e10_seed(identity, "dpc-optimization"))
                    emitted.add("dpc-optimization")
                if method == "MPC" and "seed" in design:
                    label = "mpc-optimization" if meta["arm"] != "full" else "mpc-reference-reuse"
                    yield row(identity, label, design["seed"], "sealed online control design",
                              derived=e10_seed(identity, label) if label == "mpc-optimization" else None)
            if event["kind"] == "free_controller" and "nn_fqe" in event["payload"]:
                label = f"fqe/{method}"
                seed = event["payload"]["nn_fqe"]["seed"]
                yield row(identity, label, seed, "sealed neural FQE reading", derived=e10_seed(identity, label))


def e11_rows(source, deployment=None, ensemble=None, records=None):
    yield from bundles(source, "e11", "e11/oned/production", e11_seed)
    for path in sorted((source / "runs/e11/oned/production/A").rglob("unit.json")):
        receipt = read(path)
        identity = receipt["unit_id"]
        fit, = [event["payload"] for event in receipt["events"] if event["kind"] == "fit"]
        yield from fit_rows(identity, e11_seed, len(fit["statuses"]), directory=path.parent.relative_to(source),
                            deployment=deployment, ensemble=ensemble)
        emitted = set()
        for event in receipt["events"]:
            if event["kind"] == "estimate":
                yield row(identity, "response-bootstrap", event["payload"]["bootstrap_seed"], "sealed response estimate")
            if event["kind"] == "natural_design" and "optimization_seed" in event["payload"]:
                label = "dpc-optimization"
                yield row(identity, label, event["payload"]["optimization_seed"], "sealed control design",
                          derived=e11_seed(identity, label))
                emitted.add(label)
            if event["kind"] == "corrected_design" and "optimization_seed" in event["payload"]:
                label = "dpc-optimization"
                seed = event["payload"]["optimization_seed"]
                if seed != e11_seed(identity, label):
                    raise ValueError(f"Corrected design changed its paired optimization seed: {identity}")
                if label not in emitted:
                    yield row(identity, label, seed, "sealed corrected control design")
                    emitted.add(label)
            if event["kind"] == "reading" and "nn_fqe" in event["payload"]:
                label = f"fqe/{event['method']}"
                seed = event["payload"]["nn_fqe"]["seed"]
                yield row(identity, label, seed, "sealed neural FQE reading", derived=e11_seed(identity, label))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["unit_id", "stream", "seed", "evidence"])
        writer.writeheader()
        seen = {}
        for item in rows:
            key = (item["unit_id"], item["stream"])
            if key in seen:
                if seen[key] != item["seed"]:
                    raise ValueError(f"Conflicting seeds for shared stream: {key}")
                continue
            seen[key] = item["seed"]
            writer.writerow(item)
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument('--deployment', type=Path)
    parser.add_argument('--ensemble', type=Path)
    parser.add_argument('--records', type=Path, help='Root containing extracted E10 intervention data bundle receipts')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, reader in (("e10_units.csv", e10_rows), ("e11_units.csv", e11_rows)):
        print(name, write(args.out / name, reader(args.source, args.deployment, args.ensemble, args.records)))


if __name__ == "__main__":
    main()
