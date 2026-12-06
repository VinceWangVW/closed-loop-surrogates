"""Log-only statistical linearization followed by LQR."""

import math

import numpy as np
from scipy import linalg
import torch

from pde_control.platform import dlqr
from .common import action_scale, model_batch, tensor

def fit_logged_old_gain(q, a, platform_id):
    """Estimate the old law without a plant or an intercept."""
    q, a = np.asarray(q, dtype=np.float64), np.asarray(a, dtype=np.float64)
    if q.ndim != 2 or a.ndim != 2 or len(q) != len(a) or not len(q):
        raise ValueError("Observed row count or feature dimensions disagree")
    width = min(8, q.shape[-1]) if platform_id in ("P1", "P2") else q.shape[-1]
    estimate, _, rank, _ = np.linalg.lstsq(q[:, :width], a, rcond=None)
    if rank == 0 or not np.isfinite(estimate).all() or (width == 8 and rank != 8):
        raise ValueError("Logged data do not identify the old-policy fit")
    gain = np.zeros((a.shape[-1], q.shape[-1]))
    gain[:, :width] = estimate.T
    return gain

def policy_basis(plant, harmonic_count=8):
    if plant.platform_id in ("P1", "P2"):
        return np.eye(len(plant.Q))[:, :8]
    n = len(plant.Q)
    coordinates = np.arange(n) / n
    phase = 2 * np.pi * coordinates[:, None] * np.arange(1, min(harmonic_count, (n - 1) // 2) + 1)
    return np.column_stack((np.ones(n) / np.sqrt(n), np.sqrt(2 / n) * np.cos(phase),
                            np.sqrt(2 / n) * np.sin(phase)))

def design_lr(models, plant, logged_states, old_gains, *, device="cpu", dtype="float64",
              reference_count=3000, max_iterations=20, chunk=256, vectorize=True):
    """Paired graph/plus/minus queries with the accepted radius fixed point.

    P1/P2 use the inherited eight-mode regression chart. The periodic platforms
    use the mean and the first eight sine/cosine pairs on their grid. The
    learned map supplies all responses. The plant provides only cost and
    coordinate conventions to ordinary LR.
    """
    models, logged_states, old = tuple(models), tuple(logged_states), np.asarray(old_gains, dtype=np.float64)
    if not models or not len(models) == len(logged_states) == len(old):
        raise ValueError("Pass one observed state log and an estimated old gain per model")
    if reference_count < 1 or not 1 <= max_iterations <= 20 or chunk < 1:
        raise ValueError("Invalid LR fixed point settings")
    device, dtype = torch.device(device), getattr(torch, dtype)
    basis = policy_basis(plant)
    if old.shape != (len(models), len(plant.R), len(plant.Q)) or not np.isfinite(old).all():
        raise ValueError("Each estimated old gain must have the platform's action/state shape")
    chosen = [np.random.default_rng(999).choice(len(log), reference_count, replace=False)
              for log in logged_states]
    states = np.stack([np.asarray(log, dtype=np.float64)[indices]
                       for log, indices in zip(logged_states, chosen)])
    if not np.isfinite(states).all():
        raise ValueError("LR reference states must be finite")
    projected = states @ basis
    intercept = np.ones((*projected.shape[:-1], 1))
    design = np.concatenate((projected, intercept), axis=-1)
    pinv_design = np.linalg.pinv(design)
    noises = np.random.default_rng(31337).standard_normal((reference_count, old.shape[-2]))
    pinv_noise = np.linalg.pinv(noises)
    base_actions = states @ np.swapaxes(old, -2, -1)
    state_tensor = tensor(states, device=device, dtype=dtype)
    predictor = model_batch(models, device=device, dtype=dtype, vectorize=vectorize)
    active = [True] * len(models)
    status = ["iteration_limit_median_input_radius"] * len(models)
    radii = np.repeat(.5 * action_scale(plant)[0], len(models))
    traces = [[] for _ in models]
    Q, R = (basis.T @ plant.Q @ basis), plant.R
    sqrt_action_dim = math.sqrt(old.shape[-2])
    for iteration in range(1, max_iterations + 1):
        if not any(active):
            break
        beta = radii / sqrt_action_dim
        offset = beta[:, None, None] * noises
        outputs = []
        with torch.no_grad():
            for command in (base_actions, base_actions + offset, base_actions - offset):
                actions = tensor(command, device=device, dtype=dtype)
                pieces = [predictor(q, a).cpu().double().numpy()
                          for q, a in zip(state_tensor.split(chunk, dim=1), actions.split(chunk, dim=1))]
                outputs.append(np.concatenate(pieces, axis=1) @ basis)
        on, plus, minus = outputs
        for index, enabled in enumerate(active):
            if not enabled:
                continue
            if not all(np.isfinite(output[index]).all() for output in outputs):
                active[index], status[index] = False, "nonfinite_model"
                traces[index].append({"iteration": iteration, "status": status[index]})
                continue
            closed = pinv_design[index] @ ((on[index] + plus[index] + minus[index]) / 3.)
            response = (pinv_noise @ ((plus[index] - minus[index]) / (2 * beta[index]))).T
            phi = closed[:-1].T - response @ old[index] @ basis
            try:
                gain = dlqr(phi, response, Q, R) @ basis.T
            except (linalg.LinAlgError, ValueError) as error:
                active[index], status[index] = False, "dare_no_stable_solution"
                traces[index].append({"iteration": iteration, "status": status[index], "detail": str(error)})
                continue
            deviation = float(np.sqrt(np.mean(np.sum((states[index] @ (gain - old[index]).T)**2, axis=1))))
            radius = radii[index]
            radii[index] = .5 * (radius + deviation)
            traces[index].append({
                "iteration": iteration, "input_radius": float(radius), "next_radius": float(radii[index]),
                "policy_deviation_rms": deviation, "gain": gain,
                "phi_fit": phi, "gamma_fit": response, "intercept_fit": closed[-1],
            })
            if abs(radii[index] - radius) <= .01 * radius:
                active[index], status[index] = False, "fixed_point"

    results = []
    for index, trace in enumerate(traces):
        candidates = [item for item in trace if "gain" in item]
        successful = status[index] in ("fixed_point", "iteration_limit_median_input_radius")
        if successful:
            if status[index] == "fixed_point":
                selected = candidates[-1]
            else:
                tail = sorted(candidates[-5:], key=lambda item: item["input_radius"])
                selected = tail[len(tail) // 2]
        else:
            selected = None
        results.append({
            "gain": None if selected is None else selected["gain"],
            "status": "complete" if successful else "scientific_failure",
            "termination": status[index],
            "trace": trace, "reference_indices": chosen[index],
        })
    return results
