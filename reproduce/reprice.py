"""Reprice fixed E11 gains and compare with the frozen W2 per-unit prices."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
import csv
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
THEORY = ROOT / "theory"
DATA = THEORY / "data"
for path in (ROOT, THEORY):
    sys.path.insert(0, str(path))

from pde_control.release.replay import check_file, file_pin, read_json

ATOL = 1e-8
RTOL = 1e-8
PRICES = ROOT / "results/figures/E11T/reprice/full/prices.csv"
PRICE_FIELDS = ("J_F_K", "J_F_old", "J_M_K", "J_M_old", "delta_F", "delta_M", "D",
                "D_over_Jold", "ope_candidate", "ope_old_estimated", "ope_ratio",
                "E_ope_minus_matched", "archived_ope_or_rho")
COMPONENTS = ("A", "Bx", "Bw", "Q")


def identity(row):
    return tuple(row[name] for name in ("unit", "method", "gain_source", "model"))


def scientific_fields(row):
    values = {key: row.get(key) for key in PRICE_FIELDS}
    for view in ("finite", "taylor"):
        group = row.get(view, {})
        for space in ("raw", "normalized"):
            part = group.get(space, {})
            values.update({f"{view}_{space}_{name}": part.get(name) for name in COMPONENTS})
        values[f"{view}_scaled_closure"] = group.get("scaled_closure")
    return values


def compare(observed, reference):
    if observed["status"] != reference["status"]:
        return {"status": (reference["status"], observed["status"])}
    difference = {}
    for name in ("design_status", "gain_sha256", "fallback_old", "gain_equal_old",
                 "model_failure_step_K", "model_failure_step_old"):
        result = "" if observed.get(name) is None else str(observed[name])
        if result != reference[name]:
            difference[name] = reference[name], result
    for name, actual in scientific_fields(observed).items():
        expected = float(reference[name]) if reference[name] else None
        if ((expected is None) != (actual is None) or
                expected is not None and actual is not None
                and not math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL)):
            difference[name] = expected, actual
    return difference


def configure_worker():
    from reprice_core import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def compute(job):
    from pde_control.release.runtime import FrozenInputs
    from price_e11 import one
    from reprice_core import clean, np

    unit, wanted, settings = job
    inputs, models, records, manifest, cache, unit_pin, weight_pin = settings
    record_path = check_file(records, unit_pin["path"],
                             {key: unit_pin[key] for key in ("bytes", "sha256")})
    model_path = check_file(models, weight_pin["path"],
                            {key: weight_pin[key] for key in ("bytes", "sha256")})
    record = read_json(record_path)
    if record["unit_id"] != unit or record["schema"] != "e11-oned-unit-v1":
        raise ValueError(f"Expected the signed E11 record for {unit}")
    with chdir(inputs):
        frozen = FrozenInputs(manifest, root=inputs)
        gate, _, _ = frozen.gate(record["platform"], "truth", include_mpc=False)
        plant = frozen.plant(record["platform"], gate)
        with np.errstate(all="ignore"):
            computed = one(unit, model_path, weight_pin["sha256"], record, plant, wanted, cache)
    return unit, clean(computed)


def main():
    parser = ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--audit", action="store_true", help="Replay the ten reviewed rows")
    choice.add_argument("--all", action="store_true", help="Reprice all 2,868 registered rows")
    choice.add_argument("--unit", action="append", help="Reprice all rows for this E11 unit")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--inputs", type=Path, default=ROOT / "release_data")
    parser.add_argument("--models", type=Path, default=ROOT / "release_data")
    parser.add_argument("--records", type=Path, default=ROOT / "release_data/analysis/e11")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/frozen/science_inputs.json")
    parser.add_argument("--prices", type=Path, default=PRICES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.out = args.out.resolve()
    pins = read_json(THEORY / "source_manifest.json")
    key = "../results/figures/E11T/reprice/full/prices.csv"
    if file_pin(args.prices) != pins[key]:
        raise ValueError("Reference price table differs from its release manifest")
    with args.prices.open(newline="", encoding="utf-8") as source:
        rows = {identity(row): row for row in csv.DictReader(source)}
    worklist = read_json(check_file(THEORY, "data/reprice_worklist.json", pins["data/reprice_worklist.json"]))
    if set(rows) != {(uid, *choice) for uid, choices in worklist.items() for choice in choices}:
        raise ValueError("Registered W2 worklist and expected price roster disagree")
    weights = read_json(check_file(THEORY, "data/reprice_member0.json", pins["data/reprice_member0.json"]))
    if args.audit:
        picked = read_json(check_file(THEORY, "data/reprice_audit.json", pins["data/reprice_audit.json"]))
        selected = defaultdict(list)
        for uid, *choice in picked:
            selected[uid].append(tuple(choice))
    else:
        ids = worklist.keys() if args.all else args.unit
        selected = {uid: [tuple(choice) for choice in worklist[uid]] for uid in ids}
    from pde_control.release.replay import cohort_spec

    records = args.records.resolve()
    terminal = check_file(records, "terminal_index.json", cohort_spec("e11")["index"])
    index = read_json(terminal)
    args.out.mkdir(parents=True, exist_ok=False)
    cache = args.out / "cache"
    jobs = [(uid, wanted, (args.inputs.resolve(), args.models.resolve(), records, args.manifest.resolve(),
                           cache, index["units"][uid], weights[uid]))
            for uid, wanted in selected.items()]
    start = monotonic()
    checks = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_worker) as pool:
        for uid, computed in pool.map(compute, jobs):
            for row in computed:
                key = (uid, row["method"], row["gain_source"], row["model"])
                mismatch = compare(row, rows[key])
                record = {"unit": uid, **row, "differences": mismatch}
                checks.append(record)
                print(*key, "matched" if not mismatch else mismatch, flush=True)
    with (args.out / "reprice.json").open("x", encoding="utf-8") as output:
        json.dump(checks, output, indent=2, allow_nan=False)
        output.write("\n")
    report = {"records": len(checks), "matched": sum(not row["differences"] for row in checks),
              "rtol": RTOL, "atol": ATOL, "elapsed_seconds": round(monotonic() - start, 3)}
    with (args.out / "reprice_verification.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(report))
    if report["matched"] != sum(map(len, selected.values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
