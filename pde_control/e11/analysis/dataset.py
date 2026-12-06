"""E11 A-prime canonical intake validation, separate from the historical adapter."""

from datetime import datetime

from pde_control.records import digest
from pde_control.e10.analysis.report import normalize_for_risk
from pde_control.e10.analysis.claims import PRACTICAL
from pde_control.e11.oned.ledger import METHODS, validate_append
NATURAL = ("LR", "DPC")


def check_events(body):
    entries = {}
    previous = None
    for event in body["events"]:
        key = event["kind"], event["method"]
        timestamp = datetime.fromisoformat(event["at_utc"])
        if (timestamp.utcoffset() is None or key in entries or digest(event["payload"]) != event["sha256"]
                or (previous is not None and timestamp <= previous)):
            raise ValueError(f"Invalid event ordering or seal for {body['unit_id']}/{key}")
        validate_append(entries, *key, event["payload"])
        entries[key] = event
        previous = timestamp
    if len(entries) != 18 or list(entries)[-1] != ("truth", ""):
        raise ValueError("Expected the full 18-event unit lifecycle")
    for name, event in (("free_model", "free_model"), ("decisions", "decision"), ("truth", "truth")):
        if body[name] != entries[event, ""]["payload"]:
            raise ValueError(f"The {name} export differs from its sealed payload")
    for name, event in (("controller_readings", "reading"), ("outcomes", "outcome")):
        if body[name] != {method: entries[event, method]["payload"] for method in METHODS}:
            raise ValueError(f"The {name} export differs from its sealed payload")


def reading_fields(payload, fields):
    result = {}
    for name in fields:
        item = payload.get(name, {})
        if item and item.get("information") != "free":
            raise ValueError(f"Post-evaluation evidence appeared in a free reading: {name}")
        result[name] = item.get("value")
        result[name + "_status"] = item.get("status")
    return result


def normalize_units(bodies, e10_config):
    models, natural = [], []
    for body in bodies:
        if body["schema"] != "e11-oned-unit-v1":
            raise ValueError("Expected a committed E11 A-prime unit")
        check_events(body)
        coords = {name: body[name] for name in ("unit_id", "cluster_id", "platform", "backbone", "tier", "sigma")}
        if any(coords[name] != body["binding"]["identity"][name] for name in coords):
            raise ValueError("The endpoint identity does not agree with the sealed ledger binding")
        free = body["free_model"]
        if free["information"] != "free" or body["truth"]["information"] != "truth":
            raise ValueError("Information timing labels do not match the registered schema")
        eligibility = free["eligibility"]
        kappa = reading_fields(free, ("kappa",))["kappa"]
        truth = body["truth"]
        # Preserve outcome fields, including raw/protected distinctions and failures.
        outcomes = {}
        recorded = {name: entry["deploy"] for name, entry in body["decisions"]["rules"].items()}
        for method in METHODS:
            endpoints = {**body["outcomes"][method]}
            if endpoints["design_failed"] is True:
                endpoints.update(loss_public=1., harmful=False, ruler_b="old_policy_tie")
            metrics = reading_fields(body["controller_readings"][method], (*PRACTICAL, "ens_act", "rho"))
            public = reading_fields(free, (*PRACTICAL, "D0", "L_cons", "ens_act"))
            # Some readings are per-model shared with no controller-specific value.
            public.update({key: value for key, value in metrics.items() if value is not None})
            outcomes[method] = {**endpoints, **coords, **public, "controller": method,
                                "eligible": eligibility["eligible"], "kappa": kappa,
                                "rho": metrics["rho"], "D0_LR_release": body["decisions"]["e10"].get("D0_LR_release"),
                                "rho_release": recorded.get("rho_" + method) == method}
            if method in NATURAL:
                natural.append(outcomes[method])
        models.append({**coords, "has_lr": True, "eligible": eligibility["eligible"],
                       "kappa": kappa, "corrected_c": truth["corrected_c"]["value"], "outcomes": outcomes,
                       "c": truth["c"]["value"], "state_error": truth["state_error"]["value"],
                       "abstention_reason": eligibility["reason"], "recorded_decisions": recorded})
    normalize_for_risk(natural, e10_config)
    return models, natural

