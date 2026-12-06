"""Locally remeasure one archived E10X design and seal an optional redesign."""
from __future__ import annotations

import argparse
from contextlib import chdir
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pde_control.e10 import protocol
from pde_control.e10.models import load_model
from pde_control.e10.platforms import design_initial
from pde_control.e10.platforms.references import inputs
from pde_control.e10x.measure import RECIPE, SCHEMA as MEASURE_SCHEMA, calculate, corrected_model
from pde_control.e10x.measure_io import E10_ROOT, METHODS, natural_identity
from pde_control.e10x.redesign_science import controller_design, finite_gain, predicted_cost_ratio
from pde_control.records import digest, exclusive, file_hash, read_json, write_json
from pde_control.release.runtime import FrozenInputs, GATES, utcnow
from pde_control.release.seeds import e10_seed
from reproduce.download import MANIFEST_NAME, checked_file, clean_relative, existing_or_new

LOCAL_SCOPE = "new_local_E10X_measurement"
GAIN_SCHEMA = "e10x-local-redesign-gain-v1"
REDESIGN_SCHEMA = "e10x-local-redesign-v1"
REDESIGN_TIERS = frozenset({"LOG2", "LOG3", "LOG4", "EP3"})


def published_pins(index_path, volumes, members):
    """Read release-pinned sidecars or ZIP tables without traversing payloads."""
    release = read_json(index_path)
    if release["schema"] != "closed-loop-surrogates-artifacts-v1":
        raise ValueError("Unsupported artifact index")
    known = {}
    for group in ("records", "models", "full"):
        for spec in release["groups"][group]:
            filename = clean_relative(spec["filename"])
            if len(filename.parts) != 1:
                raise ValueError("Archive filename must be a basename")
            sidecar = volumes / f"{filename}.manifest.csv"
            if sidecar.is_file():
                manifest_bytes = sidecar.read_bytes()
            else:
                with ZipFile(volumes / filename) as archive:
                    manifest_bytes = archive.read(MANIFEST_NAME)
            if hashlib.sha256(manifest_bytes).hexdigest() != spec["manifest_sha256"]:
                raise ValueError(f"Invalid volume member catalog: {filename}")
            rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8"), newline="")))
            if len(rows) != spec["files"]:
                raise ValueError(f"Wrong catalog length: {filename}")
            for row in rows:
                name = row["path"]
                if name in members:
                    pin = {"path": name, "sha256": row["sha256"], "bytes": int(row["bytes"])}
                    if name in known and known[name] != pin:
                        raise ValueError(f"Release volumes disagree at {name}")
                    known[name] = pin
    if missing := members - known.keys():
        raise FileNotFoundError(f"Required archived member pins not found: {sorted(missing)}")
    return known


def archive_case(root, frozen, index_path, volumes, slot):
    """Resolve the natural-design seals and only the original observed train split."""
    unit_dir = E10_ROOT / "units" / "A" / clean_relative(slot) / "natural"
    identity = natural_identity(unit_dir)
    bundle_dir = (E10_ROOT / "data" / "A" / identity["platform"] / identity["tier"] /
                  f"{identity['seed_index']:02d}")
    paths = {"unit": unit_dir / "receipt_primary.json", "member0": unit_dir / "member0.pt",
             "bundle": bundle_dir / "bundle.json", "train": bundle_dir / "train.npz"}
    relative = {path.as_posix() for path in paths.values()}
    archive_pins = published_pins(index_path, volumes, relative)
    pins = {name: archive_pins[path.as_posix()] for name, path in paths.items()}
    resolved = {}
    for name, record in pins.items():
        current = existing_or_new(root, record["path"])
        checked_file(current, record["bytes"], record["sha256"])
        resolved[name] = current

    receipt = read_json(resolved["unit"])
    bundle = read_json(resolved["bundle"])
    meta = receipt["metadata"]
    expected_cluster = (identity["platform"], identity["tier"], identity["seed_index"], meta["sigma"])
    actual_cluster = tuple(bundle["metadata"][k] for k in ("platform", "tier", "index", "sigma"))
    if (receipt["schema"] != "e10-registered-primary-unit-v1" or meta["identity"] != identity["unit_id"]
            or actual_cluster != expected_cluster or bundle["release"] != receipt["release"]
            or bundle["schema"] != "e10-production-data-bundle-v1"
            or receipt["input_bundle"]["path"] != paths["bundle"].as_posix()
            or bundle["datasets"]["train"]["path"] != paths["train"].as_posix()
            or bundle["datasets"]["train"]["sha256"] != pins["train"]["sha256"]):
        raise ValueError("Archived data do not bind the selected E10X natural design")

    events = receipt["events"]
    free, = [e for e in events if e["kind"] == "free_model"]
    original_d0 = free["payload"].get("D0")
    if original_d0 is not None and original_d0.get("information") != "free":
        raise ValueError("Original D0 is not a truth-free reading")
    pid = identity["platform"]
    gate = frozen.pin(f"runs/e10/stage0/platforms/{pid.lower()}/gates12/{GATES[pid]}.json")
    designs = {}
    for method in METHODS:
        event, = [e for e in events if (e["kind"], e["method"]) == ("seal", method)]
        source = event["payload"]
        if (event["at_utc"] >= free["at_utc"] or source["information"] != "free"
                or source["binding"]["assignment"] != receipt["assignment"]
                or source["binding"]["input_bundle"] != receipt["input_bundle"]
                or source["binding"]["gate"]["path"] != gate["path"]
                or source["fit"] != receipt["fit"]):
            raise ValueError("Original natural gains must be sealed before the reading")
        designs[method] = source["design"]
    import torch

    model_record = torch.load(resolved["member0"], map_location="cpu", weights_only=True, mmap=True)
    binding = model_record["binding"]
    if (model_record.get("schema") != "e10-model-v1"
            or model_record["seed"] != e10_seed(identity["unit_id"], "model-init/0")
            or binding["release"] != receipt["release"]
            or binding["assignment"] != receipt["assignment"]
            or binding["input_bundle"] != receipt["input_bundle"]
            or binding["gate"]["path"] != gate["path"]):
        raise ValueError("Deployment checkpoint does not bind the archived first-fit identity")
    pins["gate"] = gate
    pins["frozen_input_manifest_sha256"] = frozen.sha256
    case = {"identity": identity, "designs": designs, "original_d0": original_d0}
    return case, bundle, resolved["member0"], resolved["train"], pins


def measure(case, bundle, member, train, pins, plant, gate, out):
    """Compute the original measurement on its frozen design bank."""
    _, controller = inputs(plant, "DPC", gate["terminal"])
    design = (design_initial(plant), plant.Q, plant.R, controller.horizon)
    result = calculate({"measurement": RECIPE}, case, pins, bundle, member, train, design, "cpu")
    write_json(out, {**result, "scope": LOCAL_SCOPE})


def read_measurement(path, checksum, identity, expected_pins):
    if file_hash(path) != checksum:
        raise ValueError("Local measurement differs from its locked checksum")
    observed = read_json(path)
    if (observed.get("scope") != LOCAL_SCOPE or observed.get("schema") != MEASURE_SCHEMA
            or observed.get("information") != "free" or observed["inputs"] != expected_pins
            or any(observed.get(key) != value for key, value in identity.items())):
        raise ValueError("Local measurement binds a different E10X unit or source")
    return observed


def redesign(case, member, train, pins, plant, gate, measurement_sha, method, output, device):
    identity = case["identity"]
    if identity["tier"] not in REDESIGN_TIERS:
        raise ValueError("Step 2 uses the frozen E10X LOG2, LOG3, LOG4 and EP3 tiers")
    observed = read_measurement(output / "readout.json", measurement_sha, identity, pins)
    eligible = observed["eligibility"]["eligible"]
    binding = {"scope": LOCAL_SCOPE, "identity": identity, "method": method,
               "measurement_sha256": measurement_sha, "source": pins, "eligible": eligible}
    method_dir = output / method
    method_dir.mkdir(exist_ok=True)
    gain_file, result_file = method_dir / "gain.json", method_dir / "redesign.json"
    if result_file.is_file():
        result = read_json(result_file)
        if (result.get("schema") != REDESIGN_SCHEMA or result["binding"] != binding
                or result["gain_sha256"] != file_hash(gain_file)):
            raise ValueError("An already sealed redesign differs from the requested unit")
        return
    if eligible:
        import numpy as np
        import torch

        if method == "DPC":
            if device != "cuda" or torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
                raise ValueError("An eligible E10X DPC redesign requires one visible NVIDIA A100")
            torch.backends.cuda.matmul.allow_tf32 = False
        elif device != "cpu":
            raise ValueError("E10X LR redesign uses CPU")
        with np.load(train, allow_pickle=False) as archive:
            states = np.asarray(archive["q"], dtype=np.float64)
        sealed = observed["sealed_response"]
        old = np.asarray(sealed["estimated_old_gain"], dtype=np.float64)
        response = np.asarray(sealed["G"], dtype=np.float64)
        if not finite_gain(old, plant) or response.shape != plant.k_old.shape[::-1] or not np.isfinite(response).all():
            raise ValueError("The eligible response does not have the sealed finite action/state dimensions")
        model = corrected_model(load_model(member, actions=len(plant.R), device=device), old, response)
    if gain_file.exists():
        gain = read_json(gain_file)
        if gain["schema"] != GAIN_SCHEMA or gain["binding"] != binding:
            raise ValueError("A sealed gain cannot be rebound or replaced")
    else:
        if eligible:
            seed = case["designs"]["DPC"]["optimization_seed"] if method == "DPC" else None
            if method == "DPC" and (type(seed) is not int or seed < 0):
                raise ValueError("The natural DPC optimization seed was not sealed")
            checkpoint = method_dir / "dpc.checkpoint.pt" if method == "DPC" else None
            design = controller_design(method, model, plant, gate, states, old, seed=seed,
                                       checkpoint=checkpoint, binding=binding)
        else:
            design = {"status": "e10x_abstained", "gain": None,
                      "abstention": observed["eligibility"]["reason"]}
        gain = {"schema": GAIN_SCHEMA, "binding": binding, "design": design, "design_at_utc": utcnow()}
        write_json(gain_file, gain)
        gain = read_json(gain_file)
    rho = (predicted_cost_ratio(gain["design"], model, plant, gate, old) if eligible else
           {"value": None, "status": "abstained", "information": "free", "reason": observed["eligibility"]["reason"]})
    release = eligible and protocol.approved(rho["value"], 1., status=rho["status"], direction="larger")
    write_json(result_file, {"schema": REDESIGN_SCHEMA, "binding": binding,
                            "gain_sha256": file_hash(gain_file), "design_sha256": digest(gain["design"]),
                            "design_at_utc": gain["design_at_utc"], "rho_sealed_at_utc": utcnow(),
                            "rho_record": rho, "rho_release": release})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("measure", "redesign"))
    parser.add_argument("--assets", type=Path, required=True, help="Combined verified extraction root")
    parser.add_argument("--volumes", type=Path, required=True, help="Release ZIP directory or pinned per-volume sidecars")
    parser.add_argument("--artifact-index", type=Path, default=ROOT / "configs/artifacts/manifest.json")
    parser.add_argument("--inputs-manifest", type=Path, default=ROOT / "configs/frozen/science_inputs.json")
    parser.add_argument("--unit", required=True, help="PLATFORM/BACKBONE/TIER/NN without the /natural suffix")
    parser.add_argument("--out", type=Path, help="Separate work directory for local seals")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--measurement-sha256", help="SHA256 printed by the local measurement")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--plan", action="store_true", help="Check the archived input hashes and stop before numerical work")
    args = parser.parse_args()
    if args.threads < 1 or args.phase == "measure" and args.device != "cpu":
        parser.error("Measurement uses CPU and requires a positive thread count")
    if args.phase == "redesign" and (not args.method or not args.measurement_sha256):
        parser.error("Redesign requires --method and --measurement-sha256")
    if not args.plan and args.out is None:
        parser.error("Provide a separate --out directory")
    assets = args.assets.resolve(strict=True)
    frozen = FrozenInputs(args.inputs_manifest, root=assets)
    out = args.out.resolve() if args.out else None
    if out is not None and out.is_relative_to(assets):
        parser.error("Local output must be outside the immutable release assets")

    case, bundle, member, train, pins = archive_case(assets, frozen, args.artifact_index, args.volumes, args.unit)
    if args.plan:
        print(json.dumps({"scope": LOCAL_SCOPE, "identity": case["identity"], "inputs": pins}, indent=2))
        return

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    platform = case["identity"]["platform"]
    gate, _, _ = frozen.gate(platform, case["identity"]["architecture"], include_mpc=False, only_dpc=True)
    with exclusive(out / ".local-e10x.lock"), chdir(assets):
        plant = frozen.plant(platform, gate)
        if args.phase == "measure":
            path = out / "readout.json"
            if path.is_file():
                read_measurement(path, file_hash(path), case["identity"], pins)
            else:
                measure(case, bundle, member, train, pins, plant, gate, path)
            print(file_hash(path))
        else:
            redesign(case, member, train, pins, plant, gate, args.measurement_sha256,
                     args.method, out, args.device)


if __name__ == "__main__":
    main()
