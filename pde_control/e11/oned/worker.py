"""Registered one-dimensional E11 A-prime scientific phases."""

import io
import os
from pathlib import Path

import numpy as np

from pde_control.e10.production_data import load_bundle
from pde_control.e10.production_science import Science, fit_models, load_fit
from pde_control.e10x.redesign_science import true_endpoint
from pde_control.records import digest, read_json, write_json

from . import science

from .ledger import CORRECTED, METHODS, NATURAL, Ledger
from .scope import ROOT, checked, confined, pin, utc

PRODUCTION = ROOT / "production"
PHASES = (
    "dataset", "fit", "estimate", "natural-lr", "natural-dpc", "identify", "corrected-lr", "corrected-dpc",
    "reading-plan", "record-readings", "evaluate", "truth",
)
DESIGNS = {"natural-lr": "LR", "natural-dpc": "DPC", "corrected-lr": "corrected_LR",
           "corrected-dpc": "corrected_DPC"}
GPU_PHASES = frozenset({"fit", "natural-dpc", "corrected-dpc", "reading-plan"})

def dataset_path(platform, tier, index):
    return PRODUCTION / "data" / "A" / platform / tier / f"{index:02}" / "bundle.json"

def phase_path(meta, phase):
    unit = Path("runs") / meta["unit_id"]
    return unit / ("unit.json" if phase == "truth" else f"phases/{phase}.json")

def save_bootstrap(directory, draws):
    """Record a deterministic byte stream so a retry cannot substitute different draws."""
    path = directory / "bootstrap.npy"
    with io.BytesIO() as stream:
        np.save(stream, draws, allow_pickle=False)
        expected = stream.getvalue()
    if path.exists():
        if path.read_bytes() != expected:
            raise ValueError("E11 replay produced different response bootstrap coefficients")
    else:
        temporary = path.with_suffix(".pending")
        with temporary.open("wb") as stream:
            stream.write(expected)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    return pin(path)

class Unit:
    def __init__(self, ctx, meta, gate, pins, plant, device, destination):
        self.ctx, self.meta, self.gate, self.plant, self.device = ctx, meta, gate, plant, device
        self.directory = Path("runs") / meta["unit_id"]
        self.destination = destination
        bundle = dataset_path(meta["platform"], meta["tier"], meta["seed_index"])
        record = read_json(confined(bundle, PRODUCTION))
        if (record["metadata"]["sigma"] != meta["sigma"] or record["release"] != ctx.release or
                utc(record["created_at_utc"]) <= ctx.authorization.registered_at or
                record["metadata"]["platform"] != meta["platform"] or record["metadata"]["tier"] != meta["tier"] or
                record["metadata"]["index"] != meta["seed_index"]):
            raise ValueError("E11 production data were not generated under the matching registration and cluster")
        self.binding = {"release": ctx.release, "identity": meta, "dataset": pin(bundle), "inherited": pins}
        self.ledger = Ledger(self.directory / "ledger.sqlite", self.binding)
        self.fit_revision = int(Path(pins["fit_recipe"]["path"]).parent.name[-2:])

    def splits(self):
        bundle = checked(self.binding["dataset"])
        record, splits = load_bundle(bundle, self.ctx)
        if any(row["seed"] >> 56 != 48 for row in record["datasets"].values()):
            raise ValueError("E11 production row uses an incorrect seed stream")
        return splits

    def fit(self):
        metadata = {"experiment": "A", "arm": "natural", "architecture": self.meta["architecture"]}
        record, _ = fit_models(self.ctx, self.directory, self.meta["unit_id"], self.splits(), self.plant, metadata,
                               fit_attempt=self.fit_revision, device=self.device, binding=self.binding)
        if record["shuffle_seed"] >> 56 != 48 or len(record["members"]) != 5 or any(
                member["seed"] >> 56 != 48 for member in record["members"]):
            raise ValueError("E11 production fit violated its seed or ensemble policy")
        return self.ledger.record("fit", {"information": "free", "fit": pin(self.directory / "fit.json"),
                                          "statuses": [m["status"] for m in record["members"]]})

    def models(self, *, all_members=False):
        manifest = checked(self.ledger.get("fit")["fit"])
        record = read_json(manifest)
        if all_members:
            return load_fit(manifest.parent, self.plant, device=self.device, binding=self.binding)[1]
        from pde_control.e10.models import load_model
        from pde_control.e10.production_data import verify

        row = record["members"][0]["artifact"]
        if row is None:
            return [None]
        return [load_model(verify(row), actions=len(self.plant.R), device=self.device)]

    def estimate(self):
        proxy, = self.models()
        data = self.splits()
        train = data.train
        result, draws = science.estimate_response(proxy, train.q, train.a, train.y, platform=self.meta["platform"],
                                                  n_paths=train.n_paths, steps=train.steps)
        result["D0"] = science.score_d0(proxy, data, result["estimated_old_gain"])
        result["bootstrap_draws"] = save_bootstrap(self.directory, draws)
        return self.ledger.record("estimate", result)

    def identify(self):
        proxy, = self.models()
        response = self.ledger.get("estimate")
        draws = np.load(checked(response["bootstrap_draws"]), allow_pickle=False)
        from pde_control.e10.platforms import design_initial

        result = science.identify(proxy, response, draws, self.ledger.get("natural_design", "LR"),
                                  design_initial(self.plant), self.plant.k_old.shape)
        return self.ledger.record("identify", result)

    def design(self, kind, method):
        response = self.ledger.get("estimate")
        ident = self.ledger.get("identify") if method in CORRECTED else None
        if ident and not science.design_required(method, self.meta["sigma"], response, ident["eligibility"]):
            result = {"status": "e10x_abstained", "gain": None, "design_attempted": False,
                      "reason": ident["eligibility"]["reason"]}
        else:
            proxy, = self.models()
            if method in CORRECTED:
                proxy = science.model_with_response(proxy, response)
            seed = None
            if method == "DPC":
                seed = self.ctx.seed(self.meta["unit_id"], "dpc-optimization")
            elif method == "corrected_DPC":
                natural_design = self.ledger.get("natural_design", "DPC")
                seed = natural_design.get("optimization_seed", self.ctx.seed(self.meta["unit_id"], "dpc-optimization"))
            checkpoint = self.directory / f"{method.lower()}.checkpoint.pt" if method.endswith("DPC") else None
            train_states = self.splits().train.q if method.endswith("LR") else None
            result = science.controller_design(method, proxy, self.plant, self.gate, train_states, response,
                                               seed=seed, device=self.device, checkpoint=checkpoint,
                                               binding={**self.binding, "method": method})
        return self.ledger.record(kind, result, method)

    def designs(self):
        return {method: self.ledger.get("natural_design" if method in NATURAL else "corrected_design", method)
                for method in METHODS}

    def reader(self, data, members):
        reader = Science(self.ctx, self.directory, self.meta["unit_id"], {"experiment": "A", "arm": "natural"},
                         self.plant, self.gate, data, members, device=self.device)
        gain = self.ledger.get("estimate")["estimated_old_gain"]
        reader.old_estimate = np.asarray(gain) if gain is not None else None
        return reader

    @property
    def readings_file(self):
        return self.directory / "controller_readings.pending.json"

    def reading_plan(self):
        # A failed write after a decision can reuse this file, retaining first numerical payloads.
        if self.readings_file.exists():
            pending = read_json(self.readings_file)
            if pending["binding"] != self.binding:
                raise ValueError("Pending E11 reading payload belongs to another fit")
        else:
            response, ident = self.ledger.get("estimate"), self.ledger.get("identify")
            original = self.designs()
            members, data = self.models(all_members=True), self.splits()
            reader = self.reader(data, members)
            common = science.common_readings(members, data, response, original["LR"], ident, self.plant.k_old.shape)
            rho = science.predicted_ratios(members[0], response, ident["eligibility"], original, reader.initials,
                                           self.plant.Q, self.plant.R, reader.spec.horizon)
            readings = {m: {"rho": rho[m], **(reader.policy_reads(m, original[m]) if m in NATURAL else {})}
                        for m in METHODS}
            pending = {"binding": self.binding, "common": common, "readings": readings,
                       "decision": science.decisions(self.ctx.config, original, common, readings, digest)}
            write_json(self.readings_file, pending)
        self.ledger.record("free_model", pending["common"])
        registered = self.ledger.record("decision", pending["decision"])
        return {**registered, "pending_readings": pin(self.readings_file)}

    def record_readings(self):
        prior = read_json(phase_path(self.meta, "reading-plan"))
        pending = read_json(checked(prior["event"]["pending_readings"]))
        if pending["binding"] != self.binding or self.ledger.get("decision") != pending["decision"]:
            raise ValueError("E11 controller reading registration does not match the sealed rule decisions")
        return [self.ledger.record("reading", pending["readings"][method], method) for method in METHODS]

    def evaluate(self):
        results = []
        for method, design in self.designs().items():
            if (saved := self.ledger.events().get(("outcome", method))) is not None:
                results.append(saved)
                continue
            numeric = true_endpoint("LR" if method.endswith("LR") else "DPC", design,
                                    self.plant, self.gate, self.meta, self.directory, self.binding)
            attempted = design["design_attempted"]
            if not attempted:
                numeric = {**numeric, "design_failed": False, "design_failed_unprotected": False}
            results.append(self.ledger.record("outcome", {**numeric, "design_attempted": attempted,
                                                        "information": "truth"}, method))
        return results

    def truth(self):
        if ("truth", "") not in self.ledger.events():
            proxy, = self.models()
            response = self.ledger.get("estimate")
            result = science.diagnostics(proxy, response, self.ledger.get("natural_design", "LR"), self.plant)
            self.ledger.record("truth", result)
        return self.ledger.receipt()

    def execute(self, phase):
        if phase in DESIGNS:
            method = DESIGNS[phase]
            kind = "natural_design" if method in NATURAL else "corrected_design"
            self.ledger.require(kind, method)
            return self.ledger.events().get((kind, method)) or self.design(kind, method)
        barriers = {"fit": ("fit", ""), "estimate": ("estimate", ""), "identify": ("identify", ""),
                    "reading-plan": ("free_model", ""), "record-readings": ("reading", "LR"),
                    "evaluate": ("outcome", "LR"), "truth": ("truth", "")}
        kind, method = barriers[phase]
        self.ledger.require(kind, method)
        if phase in {"fit", "estimate", "identify"} and (prior := self.ledger.events().get((kind, method))):
            return prior
        return getattr(self, phase.replace("-", "_"))()
