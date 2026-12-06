"""Registered E10 execution for natural models, interventions, and the A/B/C intake."""

from contextlib import ExitStack
from datetime import datetime

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pde_control.records import exclusive, file_hash, read_json, serializable, write_json

from . import protocol
from .analysis.report import emit
from .experiment_b import DOSES, select_clusters
from .experiment_c import POLLUTION_ARMS
from .ledger import RehearsalLedger, digest

from .production_batch import design_group, presealed_design, persist_preseal
from .production_data import intervention, load_bundle, natural, pin, verify
from .production_science import Science, fit_models, load_fit

REHEARSAL_ROOT = Path("runs/e10/drill/m6")

ARCHITECTURES = {"deeponet": "DeepONet", "fno": "FNO", "unet": "U-Net", "truth": "truth"}
PLATFORMS = ("P1", "P2", "P3", "P4")
TIERS = ("LOG0", "LOG2", "LOG3", "LOG4", "EP3", "EP4")
UNIT_PHASES = ("all", "design", "mpc-reads", "readings", "nonmpc-evaluation", "mpc-evaluation", "truth")

def natural_data(context, platform, tier, index):
    if type(index) is not int or not 0 <= index <= 7:
        raise ValueError("The assignment indexes a fixed eight-unit cohort")
    sigma = context.sigma(platform, tier)
    kind = tier.rstrip("0123456789")
    gate, _, _ = context.gate(platform, "truth")
    plant = context.plant(platform, gate)
    output = context.natural_path(platform, tier, index)
    context.attach_ledger(output.parent)
    natural(context, plant, output, tier=tier, sigma=sigma, index=index, kind=kind)
    return output

def _metadata(context, assignment, *, reduced_unet=None):
    experiment, platform = assignment["experiment"], assignment["platform"]
    architecture, index = assignment["architecture"], assignment["seed_index"]
    arm, dose, tier = assignment.get("arm", "natural"), assignment.get("dose"), assignment.get("tier")
    if experiment not in {"A", "B", "C"} or architecture not in ARCHITECTURES or platform not in PLATFORMS:
        raise ValueError("Experiment, platform or backbone is outside the E10 design")
    if type(index) is not int or not 0 <= index <= 7:
        raise ValueError("Expected one of the eight frozen seed positions")
    if reduced_unet is None:
        reduced_unet = getattr(context, "lease_reduced_unet", False)
    if reduced_unet and (experiment != "A" or architecture != "unet"):
        raise ValueError("The lease variant only applies to unopened natural U-Net cells")
    if experiment == "A" and (arm != "natural" or dose is not None or architecture == "truth"):
        raise ValueError("A requires one admitted natural model")
    if experiment == "B":
        if arm == "full" and (architecture != "truth" or index != 0 or tier is not None or dose is not None):
            raise ValueError("B has one platform-level exact-model anchor")
        if arm != "full" and (architecture not in {"deeponet", "fno"} or arm not in {"repair_response", "repair_state", "dose"}
                              or (arm == "dose" and (architecture != "deeponet" or dose not in DOSES))
                              or (arm != "dose" and dose is not None)):
            raise ValueError("Unsupported selected-cluster B variant")
        if arm != "full" and not context.rehearsal and tier not in {"LOG2", "LOG3", "LOG4"}:
            raise ValueError("B variants require selected nonzero LOG cohorts")
    if experiment == "C":
        if not context.rehearsal and tier != "LOG4":
            raise ValueError("C uses the highest calibrated nonzero band")
        if arm in POLLUTION_ARMS:
            if platform not in {"P1", "P3"} or architecture != "fno" or dose is not None:
                raise ValueError("Pollution is scoped to P1/P3 FNO")
        elif architecture not in {"deeponet", "fno"} or arm not in {"dose", "double_budget"} or (
                arm == "dose" and dose not in {.1, .3}) or (arm == "double_budget" and dose is not None):
            raise ValueError("Unsupported new C arm")
    sigma = None if tier is None else context.sigma(platform, tier)
    if context.rehearsal and architecture in {"fno", "unet"} and sigma != 0.:
        raise ValueError("FNO and U-Net rehearsals use STD or zero-excitation data")
    cluster = (f"{platform}/{'pollution' if arm in POLLUTION_ARMS else 'dose'}/{index}" if experiment == "C"
               else f"{platform}/{tier}/{index}" if arm != "full" else f"{platform}/truth-anchor")
    key = f"{experiment}/{platform}/{architecture}/{tier or 'anchor'}/{index:02}/{arm}"
    if dose is not None:
        key += f"/{dose:g}"
    identity = f"{context.namespace}/{key}"
    if "selection_position" in assignment:
        key = _selection_key(assignment)
    return {"experiment": experiment, "platform": platform, "architecture": architecture,
            "backbone": ARCHITECTURES[architecture], "seed_index": index, "arm": arm, "dose": dose,
            "tier": tier, "sigma": sigma, "data_config": tier.rstrip("0123456789") if tier else None,
            "cluster_id": cluster, "identity": identity, "key": key,
            **({"ensemble_omitted_by_lease": True} if reduced_unet else {})}

def _methods(metadata, gate):
    experiment, architecture, arm = (metadata[k] for k in ("experiment", "architecture", "arm"))
    enabled_mpc = (architecture == "fno" and experiment in {"A", "B"} or arm == "full") and "MPC" in gate["matched_references"]
    methods = ["DPC"] if arm == "full" else ["LR", "DPC"]
    if experiment == "A" and not metadata.get("ensemble_omitted_by_lease"):
        methods.extend(("PESS", "PESS_LOW", "PESS_HIGH") if architecture == "deeponet" else ("PESS",))
    if enabled_mpc:
        methods.append("MPC")
    return tuple(methods)

def _selection_key(assignment):
    platform, architecture, position = (assignment[k] for k in ("platform", "architecture", "selection_position"))
    arm, dose = assignment.get("arm"), assignment.get("dose")
    if (assignment.get("experiment") != "B" or platform not in PLATFORMS
            or architecture not in {"deeponet", "fno"} or type(position) is not int or not 0 <= position < 8
            or arm not in {"repair_response", "repair_state", "dose"}
            or (arm == "dose" and (dose not in DOSES or architecture != "deeponet"))
            or (arm != "dose" and dose is not None)):
        raise ValueError("Invalid frozen B selection slot")
    key = f"B/{platform}/{architecture}/selected/{position:02}/{arm}"
    return key if dose is None else f"{key}/{dose:g}"

def _selected_assignment(context, assignment):
    if "selection_position" not in assignment:
        return assignment, None
    if any(k in assignment for k in ("source_unit", "tier", "seed_index")):
        raise ValueError("A fixed B slot must use the frozen choice rather than a supplied source")
    key = _selection_key(assignment)
    selection = context.scoped_path(assignment["selection_receipt"])
    scope = read_json(selection)
    if (scope.get("schema") != "e10-b-selection-v1" or scope.get("release") != context.release
            or (scope.get("platform"), scope.get("architecture")) != (assignment["platform"], assignment["architecture"])
            or len(scope["selected"]) > 8 or len(scope["considered"]) != 24
            or len({item["path"] for item in scope["selected"]}) != len(scope["selected"])
            or any(item not in scope["considered"] for item in scope["selected"])):
        raise ValueError("B slot selection does not bind the frozen platform and roster")
    position = assignment["selection_position"]
    if position >= len(scope["selected"]):
        return None, {"schema": "e10-b-empty-selection-slot-v1", "release": context.release,
                      "assignment": assignment, "key": key, "selection": pin(selection),
                      "selected_count": len(scope["selected"]), "rows": []}
    source_path = verify(scope["selected"][position])
    metadata = read_json(context.scoped_path(source_path))["metadata"]
    if (metadata["experiment"], metadata["platform"], metadata["architecture"]) != (
            "A", assignment["platform"], assignment["architecture"]):
        raise ValueError("Selected A source does not match B slot")
    return {**assignment, "tier": metadata["tier"], "seed_index": metadata["seed_index"],
            "source_unit": str(source_path)}, None

def _empty_slot_output(context, receipt, name):
    directory = context.base / "units" / receipt["key"]
    with exclusive(context.scoped_path(directory / "execution.lock")):
        output = directory / name
        if output.exists():
            if read_json(output) != receipt:
                raise ValueError("A sealed empty selection slot cannot change")
        else:
            write_json(output, receipt)
    return output

def _verify_receipt(context, path, *, primary=False):
    receipt = read_json(context.scoped_path(path))
    schema = "e10-registered-primary-unit-v1" if primary else "e10-registered-unit-v1"
    if receipt.get("schema") != schema or receipt.get("release") != context.release:
        raise ValueError("Unit receipt is outside the active registered workflow")
    events = receipt["events"]
    stages = {"seal": 0, "free_model": 1, "decision": 2, "free_controller": 3,
              "outcome": 4, "primary_truth": 4, "truth": 5}
    methods = {event["method"] for event in events if event["kind"] == "seal"}
    meta = receipt["metadata"]
    if not context.rehearsal:
        gate, _, _ = context.gate(meta["platform"], meta["architecture"])
        if (meta != _metadata(context, receipt["assignment"], reduced_unet=meta.get("ensemble_omitted_by_lease", False))
                or methods != set(_methods(meta, gate))):
            raise ValueError("Unit receipt differs from its frozen identity or controller roster")
    outcome_methods = methods - {"MPC"} if primary else methods
    expected = {(stage, method) for stage in ("seal", "free_controller") for method in methods}
    expected.update(("outcome", method) for method in outcome_methods)
    expected.update({("free_model", ""), ("decision", "")})
    if not primary:
        expected.add(("truth", ""))
    has_primary_truth = any(event["kind"] == "primary_truth" for event in events)
    if primary or not context.rehearsal or has_primary_truth:
        expected.add(("primary_truth", ""))
    order = [stages.get(event["kind"], -1) for event in events]
    times = [datetime.fromisoformat(event["at_utc"]) for event in events]
    if (len(receipt["rows"]) != len(outcome_methods)
            or {row["controller"] for row in receipt["rows"]} != outcome_methods or len(events) != len(expected)
            or {(event["kind"], event["method"]) for event in events} != expected
            or order != sorted(order) or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("Required chronological unit ledger phases are missing or out of order")
    payloads = {}
    indices = {}
    for index, event in enumerate(events):
        if event["unit"] != meta["identity"] or digest(event["payload"]) != event["sha256"]:
            raise ValueError("Exported event differs from its ledger seal")
        key = event["kind"], event["method"]
        payloads[key] = event["payload"]
        indices[key] = index
    decisions = payloads["decision", ""]
    if decisions["controller_reading_sha256"] != {event["method"]: event["sha256"] for event in events
                                                  if event["kind"] == "free_controller"}:
        raise ValueError("Exported controller reading differs from the registered decision")
    if has_primary_truth and (any(indices["outcome", m] > indices["primary_truth", ""] for m in methods - {"MPC"})
                              or (not primary and payloads["truth", ""] != payloads["primary_truth", ""])):
        raise ValueError("Primary truth must follow all non-MPC outcomes and match the full receipt")
    reads = {m: payloads["free_controller", m] for m in outcome_methods}
    outcomes = {m: payloads["outcome", m] for m in outcome_methods}
    truth = payloads["primary_truth" if primary else "truth", ""]
    reconstructed = _observation_rows(context, meta, payloads["free_model", ""], reads, decisions, outcomes, truth)
    if {r["controller"]: r for r in reconstructed} != {r["controller"]: r for r in receipt["rows"]}:
        raise ValueError("Exported observation rows differ from their sealed ledger values")
    return receipt

def _data_and_source(context, assignment, metadata, plant, *, require_existing=False):
    experiment, p, index, tier = (metadata[k] for k in ("experiment", "platform", "seed_index", "tier"))
    arm = metadata["arm"]
    source = None
    if experiment == "A":
        path = context.natural_path(p, tier, index)
    elif experiment == "B":
        if arm == "full":
            return None, None, None
        source_path = context.scoped_path(assignment["source_unit"])
        source = _verify_receipt(context, source_path, primary=source_path.name == "receipt_primary.json"
                                 or not context.rehearsal)
        if (source["metadata"]["experiment"] != "A" or any(
                source["metadata"][k] != metadata[k] for k in ("platform", "architecture", "tier", "seed_index"))):
            raise ValueError("A natural model and B variant must have the same frozen identity")
        if not context.rehearsal:
            scope = read_json(context.scoped_path(assignment["selection_receipt"]))
            if (scope["schema"] != "e10-b-selection-v1" or scope["release"] != context.release
                    or pin(source_path) not in scope["selected"]):
                raise ValueError("B variant source was not selected under the frozen rule")
        path = verify(source["input_bundle"])
    else:
        dose = metadata["dose"]
        path = context.base / "data" / "C" / p / f"{index:02}" / arm / f"{dose}" / "bundle.json"
        if require_existing and not path.is_file():
            raise ValueError("The prepared C data receipt is required before a later phase")
        log = context.natural_path(p, tier, index) if arm not in POLLUTION_ARMS else None
        ep = context.natural_path(p, "EP0" if context.rehearsal else "EP4", index) if arm == "dose" else None
        intervention(context, plant, path, arm=arm, dose=dose, index=index, sigma=metadata["sigma"],
                     log_source=log, ep_source=ep)
    bundle, splits = load_bundle(path, context)
    return (pin(path), bundle), splits, source

def _gate_decision(reading, threshold, *, smaller_risky=False):
    return protocol.approved(reading.get("value"), threshold, status=reading.get("status", "undefined"),
                             direction="smaller" if smaller_risky else "larger")

def _decisions(ctx, designs, background, controllers):
    lr = controllers.get("LR", {})
    lane = {**background, **lr}
    d0_threshold, lcons_threshold = (ctx.config[k] for k in ("d0_threshold", "lcons_threshold"))
    d0, lcons = (background.get(k, {}) for k in ("D0", "L_cons"))
    d0_gate = _gate_decision(d0, d0_threshold)
    compound = d0_gate and _gate_decision(lcons, lcons_threshold)
    valid = {method: not protocol.gain_design_failed(designs.get(method, {})) for method in ("LR", "DPC")}
    practical = {}
    for name, cutoff in ctx.config["practical_thresholds"].items():
        practical[name] = valid["LR"] and _gate_decision(lane.get(name, {}), -cutoff if name == "PE" else cutoff,
                                                         smaller_risky=name == "PE")
    valid["MPC"] = designs.get("MPC", {}).get("status") == "sealed_online"
    natural_rules = {method: {
        name: valid[method] and _gate_decision(readings.get(name, {}), 1.)
        for name in ("ope_design", "ope_cross", "lstd", "nn_fqe")
    } for method, readings in controllers.items() if method in valid}
    return {"D0_LR_release": d0_gate and valid["LR"], "composite_LR_release": compound and valid["LR"],
            "composite_DPC_release": compound and valid["DPC"],
            "action_ensemble_LR_release": practical.get("ens_act", False), "practical_LR_release": practical,
            "natural_release": natural_rules, "unavailable_uses_old": True,
            "controller_reading_sha256": {method: digest(body) for method, body in controllers.items()}}

def _retrieve(ledger, unit, kind, compute, *, method=""):
    try:
        return ledger.payload(unit, kind, method)
    except KeyError:
        payload = serializable(compute())
        ledger.record(unit, kind, payload, method=method)
        return payload

def _must_reject(ledger, identity, kind, method="", payload=None):
    try:
        ledger.record(identity, kind, payload if payload is not None else {"probe": "out_of_order"}, method=method)
    except ValueError as exc:
        return {"kind": kind, "method": method, "reason": str(exc)}
    raise AssertionError(f"Ledger accepted an out-of-order {kind}/{method}")

def _prove_rejections(directory, identity, methods, events):
    """Probe invalid order on the actual event payloads, even after a restart."""
    with TemporaryDirectory(dir=directory) as temporary:
        ledger = RehearsalLedger(Path(temporary) / "ordering.sqlite3")
        ledger.add_unit(identity, methods)
        first = methods[0]
        rejected = [_must_reject(ledger, identity, "free_model"),
                    _must_reject(ledger, identity, "outcome", first), _must_reject(ledger, identity, "truth")]
        controller_reads = 0
        for event in events:
            kind, method = event["kind"], event["method"]
            if kind == "decision":
                rejected.append(_must_reject(ledger, identity, "free_controller", first))
            if kind == "free_controller" and controller_reads == 0:
                rejected.append(_must_reject(ledger, identity, "free_controller", method, {"changed": True}))
            ledger.record(identity, kind, event["payload"], method=method)
            if kind == "free_controller":
                controller_reads += 1
                if controller_reads < len(methods) and controller_reads == 1:
                    rejected.append(_must_reject(ledger, identity, "outcome", method))
                if controller_reads == len(methods):
                    rejected.append(_must_reject(ledger, identity, "truth"))
        return rejected

def _prepare_locked(context, assignment, metadata, directory, device, *, require_prepared=False):
    prepared_path = directory / "prepared.json"
    if require_prepared and not prepared_path.is_file():
        raise ValueError("A staged run requires the previously prepared unit")
    gate, gate_pin, attempt = context.gate(metadata["platform"], metadata["architecture"])
    plant = context.plant(metadata["platform"], gate)
    identity = metadata["identity"]
    ledger = context.attach_ledger(directory)
    methods = _methods(metadata, gate)
    ledger.add_unit(identity, methods)
    bundle, splits, source = _data_and_source(context, assignment, metadata, plant,
                                             require_existing=require_prepared)
    binding = {"release": context.release, "assignment": assignment, "gate": gate_pin,
               "input_bundle": bundle[0] if bundle else None}
    if metadata.get("ensemble_omitted_by_lease"):
        binding["ensemble_omitted_by_lease"] = True
    if "mpc_admission_route" in gate:
        binding["mpc_admission_route"] = gate["mpc_admission_route"]
    if context.rehearsal and context.base == REHEARSAL_ROOT:
        binding["device"] = device
    fit_artifact = None
    if metadata["experiment"] == "B":
        if source is None:
            members = []
        else:
            fit_path = verify(source["fit"])
            binding["source_unit"] = pin(assignment["source_unit"])
            binding["source_fit"] = source["fit"]
            _, members = load_fit(fit_path.parent, plant, device=device)
    else:
        if require_prepared and not (directory / "fit.json").is_file():
            raise ValueError("A later phase cannot repeat missing model training")
        _, members = fit_models(context, directory, identity, splits, plant, metadata, fit_attempt=attempt,
                                device=device, binding=binding)
        fit_artifact = pin(directory / "fit.json")
    committed_input = directory / "input_binding.json"
    if committed_input.exists():
        if read_json(committed_input) != binding:
            raise ValueError("A prior attempt was bound to different controller-design inputs")
    else:
        write_json(committed_input, binding)
    if require_prepared:
        prepared = read_json(prepared_path)
        if (prepared["binding"] != binding or prepared["fit"] != fit_artifact
                or prepared["methods"] != list(methods)):
            raise ValueError("Prepared fit and phase inputs differ")
    science = Science(context, directory, identity, metadata, plant, gate, splits, members, device=device)
    return ledger, methods, bundle, binding, fit_artifact, science

def prepare_unit(context, assignment, device):
    assignment, empty = _selected_assignment(context, assignment)
    if empty is not None:
        return _empty_slot_output(context, empty, "prepared.json")
    metadata = _metadata(context, assignment)
    directory = context.base / "units" / metadata["key"]
    with exclusive(context.scoped_path(directory / "execution.lock")):
        _, methods, bundle, binding, fit, _ = _prepare_locked(context, assignment, metadata, directory, device)
        output = directory / "prepared.json"
        receipt = {"schema": "e10-production-prepared-unit-v1", "identity": metadata["identity"],
                   "binding": binding, "fit": fit, "data": bundle[0] if bundle else None,
                   "methods": list(methods)}
        if output.is_file():
            if read_json(output) != receipt:
                raise ValueError("A prepared unit cannot be changed")
        else:
            write_json(output, receipt)
        return output

def seal_batch(context, assignments, method, device, output, *, probe=False):
    """Optimize a matched group, then hand its exact artifacts to the normal unit lifecycle."""
    output = context.scoped_path(output)
    if method not in {"DPC", "PESS", "PESS_LOW", "PESS_HIGH"}:
        raise ValueError("A declared DPC method is required before fitting a batch")
    metadata = [_metadata(context, x) for x in assignments]
    directories = [context.base / "units" / x["key"] for x in metadata]
    if not 2 <= len(metadata) <= 8 or len(set(directories)) != len(directories):
        raise ValueError("Batch preseal requires two to eight distinct units")
    with ExitStack() as locks:
        for directory in sorted(directories):
            locks.enter_context(exclusive(context.scoped_path(directory / "execution.lock")))
        ready = [_prepare_locked(context, a, m, d, device)
                 for a, m, d in zip(assignments, metadata, directories)]
        if any(method not in methods for _, methods, *_ in ready):
            raise ValueError("Requested batch method is outside a unit's admitted scope")
        pins = [{"binding": binding, "fit": fit} for _, _, _, binding, fit, _ in ready]
        batch_binding = {"method": method, "ordered_units": [x["identity"] for x in metadata], "inputs": pins}
        if output.is_file():
            prior = read_json(output)
            if prior["binding"] != batch_binding:
                raise ValueError("An existing batch cannot be rebound to different units")
            if not probe:
                for artifact in prior["preseals"]:
                    verify(artifact)
            return prior
        if not probe:
            for ledger, _, _, _, _, science in ready:
                if any(event["kind"] == "seal" and event["method"] == method for event in ledger.export()):
                    raise ValueError("A sealed method cannot be designed a second time in a preseal batch")
        existing = [presealed_design(science.directory, method, binding, fit)
                    for _, _, _, binding, fit, science in ready]
        if not probe and all(existing):
            values = {science.identity: row["design"] for row, (_, _, _, _, _, science) in zip(existing, ready)}
        else:
            values = design_group([science for *_, science in ready], method,
                                  checkpoint=output.with_suffix(".checkpoint.pt"), binding=batch_binding)
        if probe:
            checks = []
            for ledger, _, _, _, _, science in ready:
                prior = ledger.payload(science.identity, "seal", method)["design"]
                current = values[science.identity]
                vectors = ("gain", "unprotected_gain")
                matched = all((current.get(key) is None and prior.get(key) is None) or (
                    current.get(key) is not None and prior.get(key) is not None and np.allclose(
                        current[key], prior[key], rtol=1e-8, atol=1e-10)) for key in vectors)
                checks.append({"unit": science.identity, "same_status": current["status"] == prior["status"],
                               "both_gain_routes_equivalent": bool(matched)})
            body = {"schema": "e10-m6-batched-seal-rehearsal-v1", "binding": batch_binding,
                    "checks": checks, "passed": all(x["same_status"] and x["both_gain_routes_equivalent"] for x in checks)}
        else:
            group_id = digest(batch_binding)
            artifacts = [persist_preseal(science, method, fit, binding, values[science.identity], group_id)
                         for _, _, _, binding, fit, science in ready]
            body = {"schema": "e10-production-dpc-preseal-group-v1", "binding": batch_binding, "preseals": artifacts}
        write_json(output, body)
        return body

def _design_seal(science, method, binding, fit):
    prepared = presealed_design(science.directory, method, binding, fit)
    design = {"design": science.design(method, binding)} if prepared is None else prepared
    return {**design, "binding": binding, "fit": fit,
            "information": "truth" if science.experiment == "B" else "free"}

def _existing(ledger, identity, kind, methods=("",)):
    try:
        return {method: ledger.payload(identity, kind, method) for method in methods}
    except KeyError:
        raise ValueError(f"All prior {kind} stages must be recorded for this unit") from None

def _phase_receipt(directory, phase, identity, binding, ledger, *, extra=None):
    destination = directory / "phases" / f"{phase}.json"
    receipt = {"schema": "e10-production-unit-phase-v1", "phase": phase, "unit": identity,
               "binding": binding, "events": ledger.export(), **(extra or {})}
    if destination.exists():
        prior = read_json(destination)
        if prior["phase"] != phase or prior["binding"] != binding:
            raise ValueError("A phase receipt is already bound to different inputs")
        return destination, prior
    write_json(destination, receipt)
    return destination, receipt

def _mpc_readings(science, design, binding, *, precompute=False):
    path = science.directory / "mpc_readings_staging.json"
    key = {"inputs": binding, "design_sha256": digest(design)}
    if path.is_file():
        receipt = read_json(path)
        if receipt["binding"] != key:
            raise ValueError("Staged MPC resource and sealed design differ")
        return receipt["readings"]
    values = science.policy_reads("MPC", design)
    if precompute:
        write_json(path, {"binding": key, "readings": values})
    return values

def _write_unit_receipt(context, destination, assignment, metadata, bundle, fit, ledger, background,
                        readings, decisions, outcomes, truth, *, primary=False, drill_rejections=False):
    identity = metadata["identity"]
    events = ledger.export()
    if primary:
        events = [event for event in events if event["kind"] != "truth"
                  and (event["kind"], event["method"]) != ("outcome", "MPC")]
    for event in events:
        event["payload"] = ledger.payload(identity, event["kind"], event["method"])
    rejected = _prove_rejections(destination.parent, identity, tuple(readings), events) if drill_rejections else []
    result = {"schema": "e10-registered-primary-unit-v1" if primary else "e10-registered-unit-v1",
              "release": context.release, "assignment": assignment, "metadata": metadata,
              "input_bundle": bundle[0] if bundle else None,
              "first_data_at_utc": bundle[1]["created_at_utc"] if bundle else None,
              "fit": fit, "events": events, "rejected_out_of_order": rejected,
              "rows": _observation_rows(context, metadata, background, readings, decisions, outcomes, truth)}
    if destination.exists():
        if read_json(destination) != result:
            raise ValueError("A sealed unit receipt cannot change on replay")
    else:
        write_json(destination, result)
    return destination, result

def run_unit(context, assignment, *, device, drill_rejections=False, phase="all"):
    if phase not in UNIT_PHASES:
        raise ValueError("Unknown unit phase")
    assignment, empty = _selected_assignment(context, assignment)
    if empty is not None:
        if phase in {"all", "nonmpc-evaluation"}:
            _empty_slot_output(context, empty, "receipt_primary.json")
        name = "receipt.json" if phase in {"all", "truth"} else f"phases/{phase}.json"
        return _empty_slot_output(context, empty, name), empty
    metadata = _metadata(context, assignment)
    if not context.rehearsal and phase in {"all", "mpc-reads", "mpc-evaluation"}:
        gate, _, _ = context.gate(metadata["platform"], metadata["architecture"])
        if "MPC" in _methods(metadata, gate):
            context.require_mpc_device(device)
    identity = metadata["identity"]
    directory = context.base / "units" / metadata["key"]
    destination = directory / "receipt.json"
    primary_path = directory / "receipt_primary.json"
    with exclusive(context.scoped_path(directory / "execution.lock")):
        if destination.exists():
            completed = primary_path if phase == "nonmpc-evaluation" and primary_path.is_file() else destination
            prior = _verify_receipt(context, completed, primary=completed == primary_path)
            if prior["assignment"] != assignment:
                raise ValueError("The immutable production assignment changed")
            return completed, prior
        ledger, methods, bundle, binding, fit_artifact, science = _prepare_locked(
            context, assignment, metadata, directory, device, require_prepared=phase != "all")

        def finish(extra=None):
            return _phase_receipt(directory, phase, identity, binding, ledger, extra=extra)

        if phase in {"all", "design"}:
            designs = {method: _retrieve(ledger, identity, "seal", lambda: _design_seal(
                science, method, binding, fit_artifact), method=method)["design"] for method in methods}
            if phase == "design":
                return finish()
        else:
            designs = {method: seal["design"] for method, seal in _existing(ledger, identity, "seal", methods).items()}
        if phase == "mpc-reads":
            if "MPC" not in methods:
                raise ValueError("Requested MPC read phase is outside this unit's scope")
            _mpc_readings(science, designs["MPC"], binding, precompute=True)
            return finish({"staged_mpc_readings": pin(directory / "mpc_readings_staging.json")})
        if phase in {"all", "readings"}:
            background = _retrieve(ledger, identity, "free_model", lambda: science.background(designs))
            staging = directory / "controller_readings_staging.json"
            if not staging.is_file():
                write_json(staging, {method: (_mpc_readings(science, design, binding) if method == "MPC" else
                                              science.policy_reads(method, design)) for method, design in designs.items()})
            readings = read_json(staging)
            decisions = _retrieve(ledger, identity, "decision", lambda: _decisions(context, designs, background, readings))
            for method, body in readings.items():
                _retrieve(ledger, identity, "free_controller", lambda: body, method=method)
            readings = _existing(ledger, identity, "free_controller", methods)
            if phase == "readings":
                return finish()
        else:
            readings = _existing(ledger, identity, "free_controller", methods)
            background = _existing(ledger, identity, "free_model")[""]
            decisions = _existing(ledger, identity, "decision")[""]
        if phase in {"all", "nonmpc-evaluation", "mpc-evaluation"}:
            active = [m for m in methods if phase == "all" or (m == "MPC") == (phase == "mpc-evaluation")]
            if not active:
                raise ValueError("Evaluation phase does not include a declared controller")
            for method in active:
                _retrieve(ledger, identity, "outcome", lambda: science.endpoints(method, designs[method], binding),
                          method=method)
            if phase in {"all", "nonmpc-evaluation"} and not context.rehearsal:
                primary_methods = tuple(m for m in methods if m != "MPC")
                primary_values = _existing(ledger, identity, "outcome", primary_methods)
                primary_truth = _retrieve(ledger, identity, "primary_truth",
                                          lambda: science.diagnostics(designs, primary_values))
                _write_unit_receipt(context, primary_path, assignment, metadata, bundle, fit_artifact, ledger,
                                    background, readings, decisions, primary_values, primary_truth, primary=True)
            if phase != "all":
                return finish()
        values = _existing(ledger, identity, "outcome", methods)
        if context.rehearsal:
            truth = _retrieve(ledger, identity, "truth", lambda: science.diagnostics(designs, values))
        else:
            primary_truth = _existing(ledger, identity, "primary_truth")[""]
            truth = _retrieve(ledger, identity, "truth", lambda: primary_truth)
        return _write_unit_receipt(context, destination, assignment, metadata, bundle, fit_artifact, ledger,
                                   background, readings, decisions, values, truth, drill_rejections=drill_rejections)

def _observation_rows(context, metadata, background, readings, decisions, outcomes, truth):
    def fields(values):
        return {key: value for name, entry in values.items()
                for key, value in ((name, entry.get("value")), (name + "_status", entry.get("status")))}

    c = truth.get("c")
    overrun = {"clip_0_1.5": False, "abs_log_c": True}[context.config["primary_c_score"]]
    c_score = None if c is None else protocol.c_score(c, overrun=overrun)
    keys = ("cluster_id", "platform", "backbone", "seed_index", "arm", "dose", "tier", "sigma", "data_config")
    return [{**{k: metadata[k] for k in keys}, "unit_id": metadata["identity"], "controller": method,
             **({"ensemble_omitted_by_lease": True} if metadata.get("ensemble_omitted_by_lease") else {}),
             **fields(background), **fields(readings[method]),
             **{k: v for k, v in outcome.items() if k not in {"protected_attempt_truth", "unprotected_attempt_truth"}},
             **truth, "c_score": c_score,
             **{k: v for k, v in decisions.items() if k != "controller_reading_sha256"}}
            for method, outcome in outcomes.items()]

def select_b(context, platform, architecture, sources, output):
    """Select the settled natural DPC cohorts in the frozen order before B jobs."""
    output = context.scoped_path(output)
    if architecture not in {"deeponet", "fno"}:
        raise ValueError("B selection is for DeepONet or FNO")
    groups = {}
    for path in sources:
        unit = _verify_receipt(context, path, primary=not context.rehearsal)
        meta = unit["metadata"]
        if (meta["experiment"], meta["platform"], meta["architecture"]) != ("A", platform, architecture):
            raise ValueError("B selection includes a nonmatching natural unit")
        row, = (row for row in unit["rows"] if row["controller"] == "DPC")
        key = meta["tier"], meta["seed_index"]
        if key in groups:
            raise ValueError("Multiple A receipts claim the same assigned data cluster")
        groups[key] = (row, pin(path))
    if set(groups) != {(tier, index) for tier in ("LOG2", "LOG3", "LOG4") for index in range(8)}:
        raise ValueError("Seal all 24 nonzero LOG units before selecting B clusters")
    rows = select_clusters([r for r, _ in groups.values()])
    retained = [groups[row["tier"], row["seed_index"]][1] for row in rows]
    body = {"schema": "e10-b-selection-v1", "release": context.release, "platform": platform,
            "architecture": architecture, "considered": [groups[k][1] for k in sorted(groups)],
            "selected": retained, "composition": [r["ruler_b"] for r in rows]}
    if output.exists():
        if read_json(output) != body:
            raise ValueError("An existing B selection cannot be changed")
    else:
        write_json(output, body)
    return body

def assemble_intake(context, unit_receipts, output, route):
    """Seal analysis input files from completed ledger exports."""
    output = context.scoped_path(output)
    if route not in {"primary", "mpc"}:
        raise ValueError("Unknown analysis route")
    unit_receipts = [context.scoped_path(path) for path in unit_receipts]
    source_pins = [pin(path) for path in unit_receipts]
    if output.exists():
        body = read_json(output)
        if (body["route"] != route or body["source_receipts"] != source_pins
                or any(file_hash(output.parent / name) != checksum for name, checksum in body["input_sha256"].items())):
            raise ValueError("An already sealed analysis intake cannot be replaced")
        for item in body.get("linked_natural_receipts", []):
            context.scoped_path(item["path"])
            verify(item)
        return body
    primary = route == "primary" and not context.rehearsal
    verified_units = {}
    skipped = []
    for path, path_pin in zip(unit_receipts, source_pins):
        body = read_json(path)
        if body.get("schema") == "e10-b-empty-selection-slot-v1":
            _, empty = _selected_assignment(context, body["assignment"])
            name = "receipt_primary.json" if primary else "receipt.json"
            if body != empty or path != context.base / "units" / body["key"] / name:
                raise ValueError("Analysis intake encountered an unverifiable empty B slot")
            skipped.append({**path_pin, "selected_count": body["selected_count"]})
        else:
            verified_units[path] = _verify_receipt(context, path, primary=primary)
    units = list(verified_units.values())
    identities = {row["metadata"]["identity"] for row in units}
    if len(set(unit_receipts)) != len(unit_receipts) or len(identities) != len(units) or not units:
        raise ValueError("Analysis intake requires distinct, completed units")
    by_experiment = {name: [r for unit in units if unit["metadata"]["experiment"] == name for r in unit["rows"]]
                     for name in "ABC"}
    natural_receipts = {}
    linked = {}
    deferred_mpc_natural = []
    for unit in units:
        assignment = unit["assignment"]
        if unit["metadata"]["experiment"] == "B" and assignment.get("source_unit"):
            path = context.scoped_path(assignment["source_unit"])
            if path in natural_receipts:
                continue
            source = verified_units.get(path) or _verify_receipt(context, path, primary=not context.rehearsal)
            linked[path] = pin(path)
            if route == "mpc" and not context.rehearsal:
                full_path = path.with_name("receipt.json")
                full = verified_units.get(full_path)
                if full is None:
                    # Only a deliberate omission from the sealed input list narrows the pair set.
                    deferred_mpc_natural.append({"source_unit": source["metadata"]["identity"],
                                                 "missing_from_authorized_sources": str(full_path)})
                    natural_receipts[path] = None
                    continue
                event_pins = {(event["kind"], event["method"], event["sha256"]) for event in full["events"]}
                if (any(source[k] != full[k] for k in ("metadata", "assignment", "input_bundle", "fit"))
                        or any((event["kind"], event["method"], event["sha256"]) not in event_pins
                               for event in source["events"])):
                    raise ValueError("MPC natural endpoint does not match the B selection's sealed primary unit")
                linked[full_path] = pin(full_path)
                source = full
            natural_receipts[path] = source
    for original in natural_receipts.values():
        if original is not None:
            by_experiment["B"].extend({**row, "arm": "natural"} for row in original["rows"]
                                      if row["controller"] in {"LR", "DPC", "MPC"})
    output.parent.mkdir(parents=True, exist_ok=True)
    for name, rows in by_experiment.items():
        emit(output.parent / f"{name}.csv", rows, fields=("unit_id", "controller"))
    config = output.parent / "analysis_config.json"
    if config.exists():
        if file_hash(config) != file_hash(context.config_path):
            raise ValueError("Analysis intake configuration differs from the frozen input")
    else:
        config.write_bytes(context.config_path.read_bytes())
    names = ("A.csv", "B.csv", "C.csv", "analysis_config.json")
    first_data = min(unit["first_data_at_utc"] for unit in units if unit["first_data_at_utc"])
    if not context.rehearsal and datetime.fromisoformat(first_data) <= context.registered_at:
        raise ValueError("Data do not follow the registered protocol")
    body = {"schema": "e10-prod-analysis-intake-v1" if not context.rehearsal else "e10-rehearsal-analysis-intake-v1",
            "route": route, "registration_sha256": context.release if not context.rehearsal else None,
            ("first_rehearsal_data_utc" if context.rehearsal else "first_production_data_utc"): first_data,
            "unit_count": len(units),
            "source_receipts": source_pins,
            "linked_natural_receipts": list(linked.values()),
            "empty_b_slots": skipped,
            **({"deferred_mpc_natural": deferred_mpc_natural} if deferred_mpc_natural else {}),
            "input_sha256": {name: file_hash(output.parent / name) for name in names}}
    write_json(output, body)
    return body
