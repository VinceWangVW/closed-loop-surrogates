"""Re-export Fig. 5's fixed P2 log slices and CPU truth rollouts."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np

from pde_control.e10.platforms import evaluation_initial, make_platform
from pde_control.e10.platforms.evaluation import _checked_step, _quadratic

from .sources import FIGURES, SOURCES

POLICIES = ("old", "natural_dpc", "rule")
ROLLOUT_STEPS = 200


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def event_payload(unit, kind, method):
    (event,) = [r for r in unit["events"] if (r["kind"], r["method"]) == (kind, method)]
    return event["payload"]


def trace(plant, initial, gain, limit):
    states, actions, costs = [initial], [], []
    step, _diagnostics = _checked_step(plant)
    failed_at = -1
    for index in range(ROLLOUT_STEPS):
        q = states[-1]
        a = q @ gain.T
        cost = float(_quadratic(q, plant.Q) + _quadratic(a, plant.R))
        if not np.isfinite(a).all() or not np.isfinite(cost):
            failed_at = index + 1
            break
        candidate = step(q[None, :], a[None, :])[0]
        if not np.isfinite(candidate).all():
            failed_at = index + 1
            break
        states.append(candidate)
        actions.append(a)
        costs.append(cost)
        if np.linalg.norm(candidate) > limit:
            failed_at = index + 1
            break
    return np.asarray(states), np.asarray(actions), np.asarray(costs), np.int64(failed_at)


def export(artifact_root, identity_file=SOURCES / "p2_export_identity.json"):
    meta = read_json(identity_file)
    admission = read_json(artifact_root / meta["gain_sources"]["old"]["file"]["path"])
    unit = read_json(artifact_root / meta["gain_sources"]["natural_dpc"]["file"]["path"])
    if unit["unit_id"] != meta["unit_id"]:
        raise ValueError("The Fig. 5 unit identifier differs from the archived selection")
    selection = unit["decisions"]["rules"]["debiased_LR"]
    if isinstance(selection, dict):
        selection = selection.get("deploy")
    if selection != "corrected_LR":
        raise ValueError(f"Expected the rule to deploy corrected LR for the frozen Fig. 5 unit, got {selection!r}")

    plant = make_platform("P2", root=artifact_root)
    archived_baseline = np.asarray(admission["per_initial_cost_truth"], dtype=np.float64)
    index = np.int64(np.abs(archived_baseline - np.median(archived_baseline)).argmin())
    if index != meta["initial_choice"]["bank_index_0_based"]:
        raise ValueError("The incumbent median-distance initial index differs")
    initial = evaluation_initial(plant)[index]
    limit = 10 * np.linalg.norm(initial)
    n_interior = plant.plant.points
    x = np.arange(1, n_interior + 1) / (n_interior + 1)
    basis = np.sqrt(2) * np.sin(np.pi * x[:, None] * np.arange(1, len(initial) + 1))
    old_gain = np.asarray(admission["gain_old_truth"], dtype=np.float64)
    if not np.array_equal(old_gain, plant.k_old):
        raise ValueError("The selected incumbent differs from the frozen P2 platform")
    gains = {
        "old": old_gain,
        "natural_dpc": np.asarray(event_payload(unit, "natural_design", "DPC")["gain"], dtype=np.float64),
        "rule": np.asarray(event_payload(unit, "corrected_design", "corrected_LR")["gain"], dtype=np.float64),
    }
    binding = {
        "x": x, "t": np.arange(ROLLOUT_STEPS + 1) * plant.dt,
        "t_stage": np.arange(ROLLOUT_STEPS) * plant.dt, "dt": plant.dt,
        "projection_basis": basis, "initial_q_native": initial, "initial_q": initial @ basis.T,
        "Q": plant.Q, "R": plant.R, "guard_norm_limit": limit, "initial_index": index,
        "policy_names": np.asarray(POLICIES), "platform": "P2", "backbone": unit["backbone"],
        "unit_id": unit["unit_id"], "cluster_id": unit["cluster_id"], "seed_index": np.int64(unit["seed_index"]),
        "seed": np.uint64(meta["seeds"]["proxy_member0"]),
    }
    spent = []
    for tag, gain in gains.items():
        states, actions, costs, failed_at = trace(plant, initial, gain, limit)
        binding.update({
            f"{tag}_q": states @ basis.T, f"{tag}_q_native": states, f"{tag}_a": actions,
            f"{tag}_stage_cost": costs, f"{tag}_t": np.arange(len(states)) * plant.dt,
            f"{tag}_t_stage": np.arange(len(costs)) * plant.dt, f"{tag}_gain": gain,
            f"{tag}_diverged": failed_at > 0, f"{tag}_divergence_step": failed_at,
        })
        spent.append(costs.sum())
    outcomes = [unit["outcomes"][method] for method in ("DPC", "corrected_LR")]
    baseline = admission["cost_truth"]
    j_initial = np.asarray([
        archived_baseline[index],
        *(outcome["protected_attempt_truth"]["per_initial_cost_truth"][index] for outcome in outcomes),
    ])
    diverged_initial = np.asarray([
        admission["per_initial_diverged_truth"][index],
        *(outcome["protected_attempt_truth"]["per_initial_diverged_truth"][index] for outcome in outcomes),
    ])
    binding.update({
        "J": np.asarray([baseline, *(r["j"] for r in outcomes)]), "J_old": baseline,
        "harmful": [False, *(r["harmful"] for r in outcomes)],
        "production_diverged": [admission["diverged_truth"], *(r["truth_diverged"] for r in outcomes)],
        "J_initial": j_initial, "J_old_initial": archived_baseline[index],
        "production_diverged_initial": diverged_initial,
        "harmful_initial": diverged_initial | (j_initial > 1.01 * archived_baseline[index]),
        "stage_cost_sum_200_or_prefix": np.asarray(spent),
    })
    for tag, source in meta["logs"].items():
        bundle = read_json(artifact_root / source["bundle"]["path"])
        pinned = bundle["datasets"]["log"]
        path = artifact_root / source["log"]["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["log"]["sha256"]:
            raise ValueError(f"The original Fig. 5 log file SHA-256 differs: {tag}")
        steps = pinned["steps"]
        start = source["path_index"] * steps
        stop = start + steps
        with np.load(path, allow_pickle=False) as arrays:
            q = np.vstack((arrays["q"][start:stop], arrays["y"][stop - 1]))
            a = arrays["a"][start:stop].copy()
        binding.update({
            f"{tag}_q": q @ basis.T, f"{tag}_q_native": q, f"{tag}_a": a,
            f"{tag}_delta": a - q[:-1] @ old_gain.T, f"{tag}_sigma": pinned["sigma"],
            f"{tag}_seed": np.uint64(pinned["seed"]),
        })
        binding["log_t"] = np.arange(steps + 1) * plant.dt
        binding["log_t_action"] = np.arange(steps) * plant.dt
    for field in ("natural_dpc_optimizer", "log4_training", "log0_trajectory_split", "log4_trajectory_split"):
        binding[f"seed_{field}"] = np.uint64(meta["seeds"][field])
    binding["metadata_json"] = json.dumps(meta, ensure_ascii=False, sort_keys=True)
    return {key: np.asarray(value) for key, value in binding.items()}


def verify(generated, reference):
    with np.load(reference, allow_pickle=False) as archived:
        if set(archived.files) != set(generated):
            raise AssertionError(f"Archive field difference: {set(archived.files) ^ set(generated)}")
        failure = []
        for key, got in generated.items():
            wanted = archived[key]
            if got.dtype != wanted.dtype or got.shape != wanted.shape or got.tobytes() != wanted.tobytes():
                detail = f"{got.dtype}/{got.shape} vs {wanted.dtype}/{wanted.shape}"
                if got.shape == wanted.shape and np.issubdtype(got.dtype, np.number):
                    detail += f"; max absolute delta {np.max(np.abs(got - wanted))}"
                failure.append(f"{key} ({detail})")
        if failure:
            raise AssertionError(f"Fig. 5 field mismatch: {', '.join(failure)}")
    print(f"{len(generated)} Fig. 5 arrays match the reference dtype, shape and bytes.")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--artifact-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("build/paper/P2.npz"))
    cli.add_argument("--reference", type=Path, default=FIGURES / "pde/P2.npz")
    args = cli.parse_args()
    arrays = export(args.artifact_root.resolve())
    verify(arrays, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    main()
