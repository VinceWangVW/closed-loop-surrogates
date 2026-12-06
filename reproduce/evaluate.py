"""Re-evaluate one-dimensional production LR/DPC gains on the frozen truth banks."""
from __future__ import annotations

import argparse
from contextlib import chdir
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pde_control.records import file_hash, read_json, serializable, write_json
from pde_control.release.runtime import FrozenInputs, PLATFORMS

ATOL = 1.e-10
RTOL = 1.e-10
METHODS = ("LR", "DPC", "corrected_LR", "corrected_DPC", "MPC")


def compare(expected, actual, path="", *, atol=ATOL, rtol=RTOL):
    """Report every scientific field that differs, including labels and vector lengths."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = expected.keys() | actual.keys()
        return {subkey: value for key in sorted(keys)
                for subkey, value in compare(expected.get(key), actual.get(key),
                                              f"{path}.{key}" if path else key, atol=atol, rtol=rtol).items()}
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        return {subkey: value for index, pair in enumerate(zip(expected, actual))
                for subkey, value in compare(*pair, f"{path}[{index}]", atol=atol, rtol=rtol).items()}
    if isinstance(expected, (float, int)) and not isinstance(expected, bool) and isinstance(actual, (float, int)) and not isinstance(actual, bool):
        if math.isclose(float(expected), float(actual), rel_tol=rtol, abs_tol=atol):
            return {}
    elif expected == actual and type(expected) is type(actual):
        return {}
    return {path: {"saved": expected, "recomputed": actual}}


def e11_endpoint(record, method, inputs):
    from pde_control.e10x.redesign_science import true_endpoint

    platform = record["platform"]
    gate, _, _ = inputs.gate(platform, record["architecture"], include_mpc=False, only_dpc=True)
    plant = inputs.plant(platform, gate)
    kind = "corrected_design" if method.startswith("corrected_") else "natural_design"
    design, = [event["payload"] for event in record["events"]
               if (event["kind"], event["method"]) == (kind, method)]
    result = true_endpoint(method.rsplit("_", 1)[-1], design, plant, gate, record, Path("."), record["binding"])
    attempted = design["design_attempted"]
    if not attempted:
        result = {**result, "design_failed": False, "design_failed_unprotected": False}
    return {**result, "design_attempted": attempted, "information": "truth"}


def e10_endpoint(record, method, inputs, *, model=None, device="cpu", output_root=None):
    from pde_control.e10.production_science import Science
    from pde_control.release.runtime import E10Context

    meta = record["metadata"]
    platform = meta["platform"]
    mpc = method == "MPC"
    gate, _, _ = inputs.gate(platform, meta["architecture"], include_mpc=mpc)
    plant = inputs.plant(platform, gate)
    event, = [row["payload"] for row in record["events"] if (row["kind"], row["method"]) == ("seal", method)]
    context = E10Context(inputs)
    if not mpc:
        fixed_gain_meta = meta if meta["arm"] == "full" else {"experiment": "A", "arm": "natural"}
        science = Science(context, Path("."), meta["identity"], fixed_gain_meta, plant, gate, None, [], device="cpu")
        return science.endpoints(method, event["design"], event["binding"])
    context.require_mpc_device(device)
    members = []
    if meta["arm"] != "full":
        if model is None:
            raise ValueError("Provide the pinned deployment member used for this MPC design")
        from pde_control.e10.models import load_model

        members = [load_model(model, actions=len(plant.R), device=device)]
    with TemporaryDirectory(prefix=".mpc-evaluation-", dir=output_root) as folder:
        science = Science(context, Path(folder), meta["identity"], meta, plant, gate, None, members, device=device)
        return science.endpoints(method, event["design"], event["binding"])


def audit_candidates(records):
    base = records / "runs/e11/oned/production/A"
    for platform in PLATFORMS:
        for method in ("LR", "DPC"):
            for i, backbone in enumerate(("deeponet", "fno", "unet")):
                path = base / platform / backbone / "LOG4" / f"{i:02}" / "unit.json"
                yield path, method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Root containing verified frozen scientific inputs")
    parser.add_argument("--manifest", type=Path, default=Path("configs/frozen/science_inputs.json"))
    parser.add_argument("--records", type=Path, help="Local records root for the fixed 24-case audit")
    parser.add_argument("--unit", type=Path, help="One portable E10 or E11 unit receipt")
    parser.add_argument("--method", choices=METHODS, help="Controller for --unit")
    parser.add_argument("--model", type=Path, help="Pinned deployment member for E10 non-anchor MPC")
    parser.add_argument("--model-sha256", help="SHA256 from the versioned model manifest")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True, help="New JSON report")
    args = parser.parse_args()
    if bool(args.records) == bool(args.unit) or bool(args.unit) != bool(args.method):
        parser.error("Use either --records, or --unit with --method")
    if args.out.exists():
        raise FileExistsError(f"Choose a new report: {args.out}")
    if args.device == "cuda" and args.method != "MPC":
        parser.error("LR and DPC truth evaluations use the recorded CPU route")
    if args.method == "MPC" and args.device != "cuda":
        parser.error("MPC truth evaluation uses the A100 route; set --device cuda")
    if bool(args.model) != bool(args.model_sha256):
        parser.error("A model and its SHA256 must be supplied together")
    model = args.model.resolve(strict=True) if args.model else None
    if model and (args.method != "MPC" or file_hash(model) != args.model_sha256):
        parser.error("The MPC model does not match its declared SHA256")
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frozen = FrozenInputs(args.manifest, root=args.inputs)
    cases = list(audit_candidates(args.records.resolve())) if args.records else [(args.unit.resolve(), args.method)]
    rows = []
    started = monotonic()
    with chdir(frozen.root):
        for path, method in cases:
            record = read_json(path)
            if record["schema"] == "e11-oned-unit-v1" and method != "MPC":
                expected = record["outcomes"][method]
                actual = e11_endpoint(record, method, frozen)
                site = str(record["unit_id"])
            elif record["schema"] in {"e10-registered-unit-v1", "e10-registered-primary-unit-v1"} and method in ("LR", "DPC", "MPC"):
                expected, = [row["payload"] for row in record["events"] if (row["kind"], row["method"]) == ("outcome", method)]
                actual = e10_endpoint(record, method, frozen, model=model, device=args.device,
                                      output_root=args.out.parent)
                site = str(record["metadata"]["identity"])
            else:
                raise ValueError("Expected a one-dimensional production record and supported method")
            actual = serializable(actual)
            mismatches = compare(expected, actual)
            rows.append({"unit": site, "method": method, "matches": not mismatches,
                         "expected_j": expected["j"], "recomputed_j": actual["j"], "mismatches": mismatches})
    passed = all(row["matches"] for row in rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {"passed": passed, "input_manifest_sha256": frozen.sha256, "device": args.device,
                          "rtol": RTOL, "atol": ATOL, "wall_seconds": monotonic() - started,
                          "rows": rows})
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
