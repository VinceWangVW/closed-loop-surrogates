"""Read the E10 design-only evidence and bind the independent E10X receipts."""

from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile

import numpy as np

from pde_control.control import array_digest
from pde_control.e10.ledger import digest
from pde_control.e10.platforms import periodic
from pde_control.records import file_hash

ROOT = Path("runs/e10x")
E10_ROOT = Path("runs/e10/production")
CASE_SCHEMA = "e10x-measurement-case-v1"
PLATFORMS = ("P1", "P2", "P3", "P4")
BACKBONES = {"deeponet": "DeepONet", "fno": "FNO", "unet": "U-Net"}
TIERS = ("LOG0", "LOG2", "LOG3", "LOG4", "EP3", "EP4")
METHODS = ("LR", "DPC")

def read_json(path):
    return json.loads(Path(path).read_bytes())

def relative_file(path, *, prefix=None):
    path = Path(path)
    if (path.is_absolute() or ".." in path.parts or not path.is_file()
            or path.resolve() != Path.cwd() / path
            or (prefix is not None and not path.is_relative_to(prefix))):
        raise ValueError(f"Expected a regular, confined input file: {path}")
    return path

def pin(path):
    path = relative_file(path)
    return {"path": str(path), "sha256": file_hash(path), "bytes": path.stat().st_size}

def checked(record, *, prefix=None):
    path = relative_file(record["path"], prefix=prefix)
    observed = pin(path)
    if observed["sha256"] != record["sha256"] or ("bytes" in record and observed["bytes"] != record["bytes"]):
        raise ValueError(f"Immutable input differs from its pin: {path}")
    return path, observed

def output_path(path):
    path = Path(path)
    if (path.is_absolute() or not path.is_relative_to(ROOT) or path == ROOT
            or path.suffix != ".json" or path.resolve() != Path.cwd() / path):
        raise ValueError(f"Use a new JSON output inside {ROOT}: {path}")
    return path

def seal(path, record):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as pending:
        json.dump(record, pending, ensure_ascii=False, allow_nan=False, indent=2)
        pending.write("\n")
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, path)
    return path

def natural_identity(unit_dir):
    prefix = E10_ROOT / "units" / "A"
    relative = Path(unit_dir).relative_to(prefix)
    platform, architecture, tier, index, arm = relative.parts
    if (platform not in PLATFORMS or architecture not in BACKBONES or tier not in TIERS
            or not re.fullmatch(r"0[0-7]", index) or arm != "natural"):
        raise ValueError(f"E10X requires one original A natural model: {unit_dir}")
    return {"unit_id": f"e10/production/A/{relative}", "platform": platform,
            "architecture": architecture, "backbone": BACKBONES[architecture], "tier": tier,
            "seed_index": int(index), "cluster_id": f"{platform}/{tier}/{int(index)}"}

def roster_entry(inputs, inputs_sha, identity, *, release, machine=None, text=None):
    path, roster_pin = checked({"path": inputs, "sha256": inputs_sha})
    roster = read_json(path)
    if (roster.get("schema") != "e10x-inputs-v1" or len(roster["units"]) != 576
            or roster["e10_registration"]["sha256"] != release
            or (machine is not None and roster["machine_spec"] != machine)
            or (text is not None and roster["spec"] != text)):
        raise ValueError("The original source roster and E10X specification differ")
    row = roster["units"][identity["unit_id"]]
    if any(row[key] != identity[key] for key in ("platform", "architecture", "tier", "seed_index")):
        raise ValueError("The E10X roster binds a different natural model")
    return row, roster_pin

def check_roster(row, records, *, required=True):
    declared = {item["path"]: item for item in row["inputs"].values()}
    if any(declared.get(item["path"]) != item for item in records.values()
           if required or item["path"] in declared):
        raise ValueError("An original E10 input does not match the E10X roster")

def _phase(path, phase, identity, binding):
    record = read_json(path)
    if (record.get("schema") != "e10-production-unit-phase-v1" or record["phase"] != phase
            or record["unit"] != identity or record["binding"] != binding):
        raise ValueError(f"The sealed E10 {phase} phase does not match the natural model")
    return record["events"]

def _sealed_payload(db, events, identity, kind, method):
    event, = [row for row in events if row["kind"] == kind and row["method"] == method]
    row, = db.execute("SELECT event.at_utc, event.sha256, payload.body FROM event JOIN payload USING(seq) "
                      "WHERE event.unit=? AND event.kind=? AND event.method=?", (identity, kind, method))
    at, checksum, body = row
    value = json.loads(body)
    if event["unit"] != identity or (event["at_utc"], event["sha256"], digest(value)) != (at, checksum, checksum):
        raise ValueError(f"The original {kind}/{method} payload differs from its E10 phase seal")
    return value, {"sha256": checksum, "at_utc": at}

def extract(unit_dir, release, inputs, inputs_sha, out):
    """Select the two design payloads and the original free-model D0 only."""
    unit_dir, out = Path(unit_dir), output_path(out)
    identifiers = natural_identity(unit_dir)
    unit = identifiers["unit_id"]
    roster, roster_pin = roster_entry(inputs, inputs_sha, identifiers, release=release)
    if Path(roster["unit_dir"]) != unit_dir:
        raise ValueError("Selected design is outside its rostered original unit")
    files = {name: relative_file(unit_dir / suffix, prefix=E10_ROOT) for name, suffix in
             {"prepared": "prepared.json", "design_phase": "phases/design.json",
              "readings_phase": "phases/readings.json", "ledger": "ledger.sqlite3"}.items()}
    sources = {name: pin(path) for name, path in files.items() if name != "ledger"}
    check_roster(roster, sources)
    prepared = read_json(files["prepared"])
    binding = prepared["binding"]
    assignment = binding["assignment"]
    expected = {key: identifiers[key] for key in ("platform", "architecture", "tier", "seed_index")}
    if (prepared.get("schema") != "e10-production-prepared-unit-v1" or prepared["identity"] != unit
            or binding["release"] != release or prepared["data"] != binding["input_bundle"]
            or assignment != roster["assignment"]
            or any(assignment.get(key) != val for key, val in expected.items())
            or (assignment["experiment"], assignment.get("arm", "natural")) != ("A", "natural")):
        raise ValueError("The prepared model and registered A assignment differ")
    design_events = _phase(files["design_phase"], "design", unit, binding)
    readings_events = _phase(files["readings_phase"], "readings", unit, binding)
    with closing(sqlite3.connect(files["ledger"].resolve().as_uri() + "?mode=ro", uri=True)) as ledger:
        ledger.execute("PRAGMA query_only=ON")
        ledger.execute("BEGIN")
        if ledger.execute("SELECT namespace, registration_sha256 FROM binding").fetchall() != [("e10/production", release)]:
            raise ValueError("The original unit ledger binds a different production registration")
        designs = {}
        events = {}
        for method in METHODS:
            payload, events[method] = _sealed_payload(ledger, design_events, unit, "seal", method)
            if payload["binding"] != binding or payload["fit"] != prepared["fit"] or payload["information"] != "free":
                raise ValueError(f"{method} is not the original sealed natural design")
            designs[method] = {key: value for key, value in payload["design"].items()
                               if key in {"gain", "status", "optimization_seed"}}
        free, events["D0"] = _sealed_payload(ledger, readings_events, unit, "free_model", "")
    d0 = free.get("D0")
    if d0 is not None and d0.get("information") != "free":
        raise ValueError("The original D0 is not a truth-free reading")
    if any(events[method]["at_utc"] >= events["D0"]["at_utc"] for method in METHODS):
        raise ValueError("The original D0 must follow both controller design seals")
    record = {"schema": CASE_SCHEMA, "identity": identifiers, "release": release, "roster": roster_pin,
              "binding": binding, "fit": prepared["fit"], "bundle": prepared["data"],
              "designs": designs, "original_d0": d0, "source_phase_pins": sources, "sealed_events": events}
    if out.exists():
        if read_json(out) != record:
            raise ValueError("The existing design-only export differs from the original sealed inputs")
        return out
    return seal(out, record)

def load_case(spec_path, spec_sha, case_path):
    spec_path, spec_pin = checked({"path": spec_path, "sha256": spec_sha})
    case_path = relative_file(case_path, prefix=ROOT)
    case_pin = pin(case_path)
    spec, case = read_json(spec_path), read_json(case_path)
    ids = case["identity"]
    expected = natural_identity(E10_ROOT / "units" / ids["unit_id"].removeprefix("e10/production/"))
    if (spec["schema"] != "e10x-spec-v1" or case["schema"] != CASE_SCHEMA or ids != expected
            or case["release"] != spec["e10_registration_sha256"] or set(case["designs"]) != set(METHODS)):
        raise ValueError("The E10X inputs do not bind the registered natural model")
    _, text_pin = checked(spec["text_spec"])
    return spec, case, {"spec": spec_pin, "text_spec": text_pin, "case": case_pin}

def load_original(case, pins):
    unit = E10_ROOT / "units" / case["identity"]["unit_id"].removeprefix("e10/production/")
    bundle_expected = E10_ROOT / "data" / "A" / case["identity"]["platform"] / case["identity"]["tier"]
    bundle_expected /= f'{case["identity"]["seed_index"]:02d}/bundle.json'
    bundle_path, pins["bundle"] = checked(case["bundle"], prefix=E10_ROOT / "data" / "A")
    fit_path, pins["fit"] = checked(case["fit"], prefix=unit)
    bundle, fit = read_json(bundle_path), read_json(fit_path)
    if (bundle_path != bundle_expected or bundle["schema"] != "e10-production-data-bundle-v1"
            or bundle["release"] != case["release"] or bundle["identity"] != str(bundle_path.parent.relative_to(E10_ROOT))
            or (bundle["metadata"]["experiment"], bundle["metadata"]["platform"], bundle["metadata"]["tier"],
                bundle["metadata"]["index"], bundle["metadata"]["sigma"])
            != ("A", case["identity"]["platform"], case["identity"]["tier"], case["identity"]["seed_index"],
                bundle["datasets"]["train"]["sigma"])
            or fit_path != unit / "fit.json" or fit["binding"] != case["binding"]):
        raise ValueError("The original training bundle and first fit differ from the design seal")
    member = fit["members"][0]
    member_path = None
    if member["artifact"] is not None:
        member_path, pins["member0"] = checked(member["artifact"], prefix=unit)
        if member_path != unit / "member0.pt":
            raise ValueError("The natural model must be the archived first fit")
    train_path, pins["train"] = checked(bundle["datasets"]["train"], prefix=bundle_path.parent)
    if train_path != bundle_path.with_name("train.npz"):
        raise ValueError("E10X can read only the original training arrays")
    return bundle, fit, member_path, train_path

def design_inputs(spec, platform, pins):
    controls = spec["platforms"][platform]
    design_path, pins["design_bank"] = checked(controls["design_bank"])
    with np.load(design_path, allow_pickle=False) as archive:
        initials = archive[controls["design_key"]]
        if platform in ("P1", "P2"):
            q_cost, r_cost = archive["Q"], archive["R"]
        else:
            configuration = periodic.SPECS[platform]
            q_cost = np.eye(configuration.points) / configuration.points
            r_cost = np.eye(configuration.actuator_count) * configuration.action_weight
    if (initials.shape != (256, len(q_cost)) or initials.dtype != np.float64
            or array_digest(initials) != controls["design_initial_sha256"]
            or controls["horizon"] not in (50, 75)):
        raise ValueError("Design bank or OPE horizon differs from the frozen E10 protocol")
    return initials, q_cost, r_cost, controls["horizon"]
