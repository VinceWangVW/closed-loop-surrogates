"""Numerical phases of the registered per-unit workflow."""

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from pde_control.e8.readings import fit_ls_response
from pde_control.records import file_hash, read_json, write_json

from . import fqe, protocol
from .controllers import MPC, design_dpc, design_lr, fit_logged_old_gain, linear_policy
from .experiment_b import construct
from .models import TrainingUnit, fit_units, load_model, save_model
from .platforms import (DEFAULT_DIVERGENCE_STEPS, DEFAULT_POLICY_STEPS, MPC_COUNT, MPC_READING_COUNT,
                        design_initial, evaluation_initial)
from .platforms.anchor_mpc import anchor_policy
from .platforms.evaluation import evaluate
from .platforms.positive import recipe_for
from .platforms.references import inputs
from .platforms.stage0 import _rollout_record
from .production_data import pin, verify
from .readings import free_background, policy_readings, truth_readings

PESSIMISTIC = ("PESS_LOW", "PESS", "PESS_HIGH")

def _as_numpy(model, device):
    def forward(q, a):
        with torch.no_grad():
            q, a = (torch.as_tensor(x, dtype=torch.float64, device=device) for x in (q, a))
            return model(q, a).detach().cpu().double().numpy()

    return forward

def checked_reference(gate, method):
    path = Path(gate["matched_references"][method])
    if file_hash(path) != gate["matched_reference_sha256"][method]:
        raise ValueError(f"The stage-0 {method} receipt no longer matches the admitted platform")
    summary = read_json(path)
    if not summary["valid"]:
        raise ValueError(f"Stage-0 {method} reference is invalid")
    return summary

def same_data_truth_lr(plant, states, old_estimate, *, options=None):
    """Compute the nonlinear same-data LR reference on the CPU route."""
    exact = plant.differentiable(device="cpu", dtype=torch.float64)
    options = {**(options or {}), "device": "cpu"}
    design = design_lr([exact], plant, [states], [old_estimate], **options)[0]
    evaluation = None if protocol.gain_design_failed(design) else evaluate(plant, linear_policy(design["gain"]))
    return design, evaluation

def fit_models(context, directory, unit, data, plant, metadata, *, fit_attempt, device, binding):
    output = directory / "fit.json"
    if output.exists():
        return load_fit(directory, plant, device=device, binding=binding)
    n_members = 5 if metadata["experiment"] == "A" and not metadata.get("ensemble_omitted_by_lease") else 1
    recipe = recipe_for(plant.platform_id, metadata["architecture"], fit_attempt)
    if metadata["arm"] == "double_budget":
        recipe = replace(recipe, schedule_rows=context.train_rows)
    if context.rehearsal:
        recipe = replace(recipe, epochs=1)
    initials = [context.seed(unit, f"model-init/{index}") for index in range(n_members)]
    shuffle = context.seed(unit, "shared-model-shuffle")
    training = [TrainingUnit(data.train, seed, shuffle) for seed in initials]
    periodic = plant.platform_id in {"P3", "P4"}
    if n_members == 1 or device == "cuda":
        fits = fit_units(training, recipe, plant.S, device=device, periodic=periodic, batched=n_members > 1,
                         checkpoint=directory / "training.checkpoint.pt", binding=binding)
    else:
        fits = [fit_units([member], recipe, plant.S, device=device, periodic=periodic, batched=False,
                          checkpoint=directory / f"member{index}.checkpoint.pt",
                          binding={**binding, "member": index})[0] for index, member in enumerate(training)]
    members = []
    for index, (result, seed) in enumerate(zip(fits, initials)):
        path = directory / f"member{index}.pt"
        model = result["model"]
        row = {"status": result["status"], "updates": result["updates"], "seed": seed, "artifact": None}
        if model is not None:
            save_model(path, model, recipe, seed=seed, periodic=plant.platform_id in {"P3", "P4"}, binding=binding)
            row["artifact"] = pin(path)
        members.append(row)
    write_json(output, {"binding": binding, "recipe": asdict(recipe), "members": members, "shuffle_seed": shuffle})
    return load_fit(directory, plant, device=device, binding=binding)

def load_fit(directory, plant, *, device, binding=None):
    record = read_json(directory / "fit.json")
    if binding is not None and record["binding"] != binding:
        raise ValueError("Fitted models are bound to another production assignment")
    members = [load_model(verify(row["artifact"]), actions=len(plant.R), device=device)
               if row["artifact"] is not None else None for row in record["members"]]
    return record, members

class Science:
    def __init__(self, context, directory, identity, metadata, plant, gate, splits, members, *, device):
        self.context, self.directory, self.identity = context, directory, identity
        self.metadata, self.plant, self.gate, self.data = metadata, plant, gate, splits
        self.members, self.device = members, device
        self.experiment = metadata["experiment"]
        self.anchor = metadata["arm"] == "full"
        self.dpc_ref = checked_reference(gate, "DPC")
        self.terminal, self.spec = inputs(plant, "DPC", gate["terminal"])
        self.mpc_ref = checked_reference(gate, "MPC") if "MPC" in gate["matched_references"] else None
        self.admission = read_json(gate["admission"])
        if file_hash(gate["admission"]) != gate["admission_sha256"]:
            raise ValueError("Old-policy evaluation receipt differs from its gate")
        self.initials = design_initial(plant)
        self.holdout_initials = evaluation_initial(plant)
        self.exact = self.proxy = None
        self.lr_config = {"device": "cpu"}
        if context.rehearsal:
            self.spec = replace(self.spec, horizon=3, iterations=2)
            self.lr_config.update(reference_count=min(len(splits.train.q), 300) if splits else 300, max_iterations=2)
        if self.experiment == "B" and (self.anchor or members[0] is not None):
            self.exact = plant.differentiable(device=device, dtype=torch.float64)
            self.proxy = construct(members[0] if members else None, self.exact, plant.k_old,
                                   arm=metadata["arm"], dose=metadata["dose"])
        elif members:
            self.proxy = members[0]
        self.available = self.proxy is not None
        self.usable_members = [model for model in members if model is not None]
        self.reader = (_as_numpy(self.proxy, device) if self.experiment == "B" else self.proxy)
        self.old_estimate = None
        if self.data is not None:
            try:
                self.old_estimate = fit_logged_old_gain(splits.train.q, splits.train.a, plant.platform_id)
            except (ValueError, np.linalg.LinAlgError):
                pass
        self.next_rms = (float(np.sqrt(np.mean(np.sum(splits.validation.y**2, axis=1))))
                         if splits is not None else None)

    def design(self, method, binding):
        if self.anchor and method == "DPC":
            return {"status": "stage0_reference_reused", "reference": pin(self.gate["matched_references"]["DPC"])}
        if not self.available:
            return {"status": "training_nonfinite", "gain": None}
        if method == "MPC":
            terminal, spec = inputs(self.plant, "MPC", self.gate["terminal"], mpc_profile=self.mpc_ref["mpc_profile"])
            spec = replace(spec, horizon=3, iterations=2) if self.context.rehearsal else spec
            seed = self.mpc_ref["best_seed"] if self.anchor else self.context.seed(self.identity, "mpc-optimization")
            return {"status": "sealed_online", "specification": asdict(spec), "seed": seed,
                    "terminal": terminal, "anchor_route": self.context.anchor_route(self.plant.platform_id) if self.anchor else None}
        if method == "LR":
            if self.old_estimate is None:
                return {"status": "logged_old_gain_unidentified", "gain": None}
            model = self._lr_model()
            result = design_lr([model], self.plant, [self.data.train.q], [self.old_estimate], **self.lr_config)[0]
            return {**result, "device": "cpu"}
        penalty = {}
        if method in PESSIMISTIC:
            if len(self.usable_members) != 5:
                return {"status": "training_nonfinite_ensemble", "gain": None}
            weight = self.context.config["lambda"]
            weight = {"PESS_LOW": weight / 4., "PESS": weight, "PESS_HIGH": weight * 4.}[method]
            penalty = {"ensemble": [self.members], "weights": [weight], "next_state_rms": [self.next_rms]}
        seed = self.context.seed(self.identity, "dpc-optimization")
        selected = design_dpc([self.proxy], self.plant, self.initials, self.terminal, spec=self.spec,
                              seeds=[seed], device=self.device,
                              stop_after=None, checkpoint=self.directory / f"{method.lower()}.checkpoint.pt",
                              binding={**binding, "method": method}, **penalty)[0]
        return {**selected, "optimization_seed": seed, "penalty_weight": penalty["weights"][0] if penalty else None}

    def background(self, designs):
        if not self.available or self.data is None:
            return {}
        gain = designs.get("LR", {}).get("gain")
        ensemble = self.usable_members if self.experiment == "A" and len(self.usable_members) == 5 else [self.reader]
        result = free_background(ensemble, train=self.data.train, validation=self.data.validation, log=self.data.log,
                                 estimated_old_gain=self.old_estimate, lr_gain=gain, paths=self.data.paths)
        if self.experiment == "B":
            for name, entry in result.items():
                if name != "PE":
                    entry["information"] = "truth"
        return result

    def _lr_model(self):
        if self.device == "cpu":
            return self.proxy
        member = deepcopy(self.members[0]).cpu()
        if self.experiment != "B":
            return member
        exact = self.plant.differentiable(device="cpu", dtype=torch.float64)
        return construct(member, exact, self.plant.k_old, arm=self.metadata["arm"], dose=self.metadata["dose"])

    def _mpc_policy(self, design, protected):
        from .controllers import MPCSpec

        self.context.require_mpc_device(self.device)
        spec, terminal = MPCSpec(**design["specification"]), design["terminal"]
        if self.anchor:
            route = self.context.anchor_route(self.plant.platform_id) if protected and self.device == "cuda" else "serial"
            return anchor_policy(self.plant, terminal, spec, design["seed"], device=self.device,
                                 protected=protected, route=route)
        return MPC(self.proxy, self.plant, terminal, spec=spec, seed=design["seed"],
                   device=self.device, protected=protected)

    def policy_reads(self, method, design):
        if (self.experiment != "A" or self.old_estimate is None or method in PESSIMISTIC or
                (method == "MPC" and design["status"] != "sealed_online") or
                (method != "MPC" and protocol.gain_design_failed(design))):
            return {}
        is_mpc = method == "MPC"
        bank = self.holdout_initials[:MPC_READING_COUNT] if is_mpc else self.initials
        horizon = design["specification"]["horizon"] if is_mpc else self.spec.horizon
        policy = self._mpc_policy(design, True) if is_mpc else linear_policy(design["gain"])
        reads = policy_readings(self.usable_members, policy, old_gain=self.old_estimate, initials=bank,
                                Q=self.plant.Q, R=self.plant.R, horizon=horizon,
                                next_state_rms=self.next_rms, mpc=is_mpc)
        if not is_mpc:
            gain = np.asarray(design["gain"], dtype=np.float64)
            common = (self.data.train, bank, gain, self.old_estimate, self.plant.Q, self.plant.R)
            reads["lstd"] = fqe.lstd(*common, horizon=horizon)
            if self.plant.platform_id != "P1":
                options = self.context.config.get("nn_fqe_recipe", {})
                if self.context.rehearsal:
                    options = {**options, "steps": 4, "target_every": 2}
                seed = self.context.seed(self.identity, f"fqe/{method}")
                value = fqe.neural(*common, horizon=horizon, seed=seed, device=self.device, **options)
                reads["nn_fqe"] = {**value, "seed": seed}
        return reads

    def endpoints(self, method, design, binding):
        is_mpc = method == "MPC"
        old = self.admission["old_cost_mpc64_truth" if is_mpc else "cost_truth"]
        ref = self.mpc_ref if is_mpc else self.dpc_ref
        public = self.gate["public_reference"]["mpc64" if is_mpc else "common256"]["best_cost"]
        if design["status"] == "stage0_reference_reused":
            return self._price(method, old, ref["best_cost"], public, None, False,
                               reused=ref["best_per_initial_cost_truth"])
        failed = (design["status"] != "sealed_online" if is_mpc else protocol.gain_design_failed(design))
        result = raw = None
        if not failed:
            if is_mpc:
                projected = DEFAULT_POLICY_STEPS if not self.context.rehearsal else 3
                kwargs = {"initial_count": MPC_COUNT, "horizon": projected, "divergence_steps": projected}
                result = evaluate(self.plant, self._mpc_policy(design, True), **kwargs,
                                  checkpoint=self.directory / "mpc-protected.checkpoint.pt", checkpoint_binding=binding)
                raw = evaluate(self.plant, self._mpc_policy(design, False), **kwargs,
                               checkpoint=self.directory / "mpc-unprotected.checkpoint.pt", checkpoint_binding=binding)
                failed = result.design_failed
            else:
                tail = 75 if self.context.rehearsal else DEFAULT_DIVERGENCE_STEPS
                result = evaluate(self.plant, linear_policy(design["gain"]), divergence_steps=tail)
                if design.get("unprotected_gain") is not None:
                    raw_gain = design["unprotected_gain"]
                    raw = (result if np.array_equal(raw_gain, design["gain"]) else
                           evaluate(self.plant, linear_policy(raw_gain), divergence_steps=tail))
        priced = self._price(method, old, ref["best_cost"], public, result, failed)
        if raw is not None:
            if raw.design_failed:
                raw_cost = old
                raw_value = protocol.fallback_outcome(old, ref["best_cost"])
                raw_public = protocol.fallback_outcome(old, public)
            else:
                raw_cost = raw.cost
                raw_value = protocol.outcome(raw_cost, old, ref["best_cost"], diverged=raw.diverged)
                raw_public = protocol.outcome(raw_cost, old, public, diverged=raw.diverged, lr_public=True)
            priced.update(j_unprotected=raw_cost, loss_unprotected=raw_value.loss, ruler_b_unprotected=raw_value.ruler_b,
                          loss_public_unprotected=raw_public.loss,
                          diverged_unprotected=raw.diverged and not raw.design_failed, design_failed_unprotected=raw.design_failed,
                          unprotected_attempt_truth=_rollout_record(raw))
        return priced

    def _price(self, method, old, matched, public, result, failed, *, reused=None):
        is_lr, is_mpc = method == "LR", method == "MPC"
        costs = result.per_initial_cost if result is not None else reused
        raw_cost = result.cost if result is not None else (float(np.mean(reused)) if reused is not None else None)
        diverged = result.diverged if result is not None else False
        j = old if failed else raw_cost
        target = public if is_lr else matched
        match = protocol.fallback_outcome(old, target) if failed else protocol.outcome(j, old, target, diverged=diverged, lr_public=is_lr)
        common = (protocol.fallback_outcome(old, public) if failed else
                  protocol.outcome(j, old, public, diverged=diverged, lr_public=True))
        old64 = self.admission["old_cost_mpc64_truth"]
        j64 = (old64 if failed else float(np.mean(costs[:MPC_COUNT])) if costs is not None and
               np.isfinite(costs[:MPC_COUNT]).all() else None)
        costs64_valid = not diverged or (result is not None and not result.diverged_rows[:MPC_COUNT].any())
        return {"j": j, "j_old": old, "j_ref": target, "j_mpc64": j64 if costs64_valid or failed else None,
                "j_ref_public": public, "loss": match.loss, "loss_public": 1. if failed else common.loss,
                "ruler_b": match.ruler_b, "fixed_loss_near": match.fixed_loss_near,
                "harmful": common.harmful, "design_failed": failed,
                "truth_diverged": False if failed else diverged, "attempted_j": raw_cost,
                "attempted_diverged": diverged if result is not None else None,
                "protected_attempt_truth": _rollout_record(result) if result is not None else None,
                "design_failure_count": (int(result.design_failure_rows.sum()) if result is not None and
                                         result.design_failure_rows is not None else None),
                "public_initial_count": MPC_COUNT if is_mpc else len(self.holdout_initials)}

    def diagnostics(self, designs, outcomes):
        if self.data is None:
            return {}
        lr = designs.get("LR", {})
        lr_gain = None if protocol.gain_design_failed(lr) else np.asarray(lr["gain"], dtype=np.float64)
        values = {"c": None, "state_error": None}
        if self.available and lr_gain is not None:
            values.update({name: record["value"] for name, record in truth_readings(
                self.reader, self.plant.true_step, self.initials, true_old_gain=self.plant.k_old,
                lr_gain=lr_gain).items()})
        elif self.available:
            # State-side error is still measurable without a learned LR direction.
            values["state_error"] = truth_readings(self.reader, self.plant.true_step, self.initials,
                                                   true_old_gain=self.plant.k_old, lr_gain=self.plant.k_old)["state_error"]["value"]
        if self.plant.platform_id == "P1":
            values.update(self._least_squares())
        if "LR" in outcomes and (self.plant.platform_id == "P1" or self.old_estimate is not None):
            values.update(self._lr_truth(outcomes["LR"]))
        return values

    def _lr_truth(self, outcome_row):
        if self.plant.platform_id == "P1":
            ref = checked_reference(self.gate, "LR")["best_cost"]
        else:
            real, truth = same_data_truth_lr(self.plant, self.data.train.q, self.old_estimate, options=self.lr_config)
            if truth is None:
                return {"lr_method_reference_status": real["termination"]}
            ref = None if truth.diverged else truth.cost
        cost, old = outcome_row["j"], outcome_row["j_old"]
        relative = None if ref is None or cost is None else cost / ref - 1.
        result = (protocol.outcome(cost, old, ref, diverged=outcome_row["truth_diverged"]) if ref is not None else None)
        return {"lr_method_j_ref": ref, "lr_method_relative_excess": relative,
                "lr_method_partition": result.ruler_b if result is not None else None,
                "method_harm": ref > 1.01 * old if ref is not None else None}

    def _least_squares(self):
        train, validation = self.data.train, self.data.validation
        fitted = fit_ls_response(train.q, train.a, train.y)
        readout = {"same_data_ls_status": fitted["status"], "same_data_ls_relative_holdout_error": None,
                   "same_data_ls_action_error": None}
        if fitted["status"] == "complete":
            A, B = np.asarray(fitted["Ahat"]), np.asarray(fitted["Bhat"])
            resid = validation.q @ A.T + validation.a @ B.T - validation.y
            readout.update(same_data_ls_relative_holdout_error=float(np.linalg.norm(resid) / np.linalg.norm(validation.y)),
                           same_data_ls_action_error=float(np.linalg.norm(B - self.plant.gamma) / np.linalg.norm(self.plant.gamma)))
        return readout
