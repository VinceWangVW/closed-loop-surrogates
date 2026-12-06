"""Regenerate four E11 log files from the original frozen inputs and seeds."""
from __future__ import annotations

import argparse
from contextlib import chdir
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pde_control.e10.production_data import natural
from pde_control.e11.oned.worker import dataset_path
from pde_control.records import file_hash, read_json, write_json
from pde_control.release.run import populate
from pde_control.release.runtime import E11Context, FrozenInputs, PLATFORMS


def array_differences(actual, expected):
    if not expected.is_file():
        return None
    with np.load(actual, allow_pickle=False) as a, np.load(expected, allow_pickle=False) as b:
        if set(a.files) != set(b.files) or any(a[key].shape != b[key].shape or a[key].dtype != b[key].dtype
                                               for key in a.files):
            raise ValueError("Regenerated data schema differs from the archived NPZ")
        return {key: {"unequal_entries": int(np.count_nonzero(a[key] != b[key])),
                      "max_abs_diff": float(np.max(np.abs(a[key] - b[key])))} for key in a.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("configs/frozen/science_inputs.json"))
    parser.add_argument("--original", type=Path, required=True, help="Root with archived E11 data bundle manifests")
    parser.add_argument("--out", type=Path, required=True, help="New validation receipt")
    args = parser.parse_args()
    inputs = FrozenInputs(args.manifest, root=args.inputs)
    original = args.original.resolve(strict=True)
    if args.out.exists():
        parser.error("Choose a new receipt path")
    cases = [(p, dataset_path(p, "LOG0", 0)) for p in PLATFORMS]
    rows = []
    started = monotonic()
    with TemporaryDirectory(prefix="closed-loop-data-replay-") as directory:
        work = Path(directory).resolve()
        populate(work, inputs)
        local = FrozenInputs(inputs.manifest, root=work)
        context = E11Context(local)
        with chdir(work):
            for platform, relative in cases:
                gate, _, _ = local.gate(platform, "truth", include_mpc=False, only_dpc=True)
                plant = local.plant(platform, gate)
                old = read_json(original / relative)["datasets"]
                result = natural(context, plant, relative, tier="LOG0", sigma=0., index=0, kind="LOG")
                actual = result["datasets"]
                for name, item in actual.items():
                    expected = old[name]
                    rows.append({"platform": platform, "split": name, "seed": str(item["seed"]),
                                 "seed_matches": item["seed"] == expected["seed"],
                                 "sha256": item["sha256"], "expected_sha256": expected["sha256"],
                                 "fingerprint_matches": item["fingerprint"] == expected["fingerprint"],
                                                              "sha256_matches": file_hash(item["path"]) == expected["sha256"],
                                 "array_differences": array_differences(Path(item["path"]), original / expected["path"])})
    log_passed = all(row["seed_matches"] and row["sha256_matches"] for row in rows if row["split"] == "log")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {"log_passed": log_passed, "input_manifest_sha256": inputs.sha256,
                         "device": "cpu", "wall_seconds": monotonic() - started, "rows": rows})
    return 0 if log_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
