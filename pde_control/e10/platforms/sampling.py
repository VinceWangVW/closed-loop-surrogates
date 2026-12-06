"""Data-only stage-0 E10 samplers with exact path lengths and seed custody."""

import math

import numpy as np

from pde_control.platform import A_RMS, Dataset, PROCESS_STD, generate_data

STEPS = {"STD": 1, "LOG": 100, "EP": 10}

def action_scale(plant, *, standard=False):
    """Historical log scale or an analogous platform-specific fixed scale."""
    if not standard and plant.platform_id in ("P1", "P2"):
        return A_RMS
    old = getattr(plant, "default_old_gain", plant.k_old)
    return float(np.sqrt(np.trace(old @ plant.sigma0 @ old.T) / len(old)))

def process_scale(plant):
    if plant.platform_id in ("P1", "P2"):
        return PROCESS_STD
    return 1e-3 * plant.spec.initial_rms

def _paths(plant, sigma, seed, count, steps, *, batch_size=None):
    n_paths = count // steps
    rng = np.random.default_rng(seed)
    initial = plant.initial_states(rng, n_paths)
    excitation = (sigma * action_scale(plant)
                  * rng.standard_normal((n_paths, steps, len(plant.R))))
    disturbance = process_scale(plant) * rng.standard_normal((n_paths, steps, len(plant.Q)))
    states = np.empty_like(disturbance)
    clean = np.empty_like(disturbance)
    observed = np.empty_like(disturbance)
    actions = np.empty_like(excitation)
    path_batch = n_paths if batch_size is None else batch_size
    for offset in range(0, n_paths, path_batch):
        rows = slice(offset, offset + path_batch)
        state = initial[rows]
        for index in range(steps):
            action = state @ plant.k_old.T + excitation[rows, index]
            next_clean = plant.true_step(state, action)
            next_observed = next_clean + disturbance[rows, index]
            states[rows, index] = state
            actions[rows, index] = action
            clean[rows, index] = next_clean
            observed[rows, index] = next_observed
            state = next_observed
    return Dataset(states.reshape(count, -1), actions.reshape(count, -1), observed.reshape(count, -1),
                   clean.reshape(count, -1), float(sigma), seed, n_paths, steps)

def _standard(plant, seed, count, *, batch_size):
    # Broaden the state bank with the same radial factor used by E5. Query
    # independent actions so that STD is a solver positive control, not a log.
    state_seed, action_seed, process_seed = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(state_seed)
    state = plant.initial_states(rng, count) * rng.uniform(0., 1.5, (count, 1))
    action = action_scale(plant, standard=True) * np.random.default_rng(action_seed).standard_normal(
        (count, len(plant.R)))
    noise = process_scale(plant) * np.random.default_rng(process_seed).standard_normal(state.shape)
    clean = np.empty_like(state)
    for start in range(0, count, batch_size):
        rows = slice(start, start + batch_size)
        clean[rows] = plant.true_step(state[rows], action[rows])
    return Dataset(state, action, clean + noise, clean, 0., seed, 0, 1)

def sample(plant, kind, sigma, seed, *, count, batch_size=None):
    """Sample one split from its already declared random stream.

    Drawing all stochastic inputs before changing the numerical batch size
    makes batching a purely computational change. Data order is path-major.
    """
    if kind not in STEPS:
        raise ValueError(f"Unsupported E10 sampled data kind: {kind}")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Sampling requires an unsigned 64-bit split seed")
    if not math.isfinite(sigma) or sigma < 0.:
        raise ValueError("Excitation must be finite and nonnegative")
    steps = STEPS[kind]
    if type(count) is not int or count <= 0 or count % steps:
        raise ValueError(f"{kind} requires a positive integer count of whole transition blocks")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("Batch size must be a positive integer")
    if kind == "STD":
        if sigma != 0:
            raise ValueError("Standard data uses its independent action distribution")
        return _standard(plant, seed, count, batch_size=batch_size or 1024)
    if plant.platform_id in ("P1", "P2") and batch_size is None:
        return generate_data(plant, sigma, seed, n_paths=count // steps, steps=steps)
    return _paths(plant, sigma, seed, count, steps, batch_size=batch_size)
