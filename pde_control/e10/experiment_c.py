"""E10 paired dose, budget and continuous-history data-only operations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pde_control.e7b.l2.readings import observed_jump_readings
from pde_control.platform import Dataset
from .platforms.sampling import action_scale, process_scale

DOSES = (0., .1, .3, 1.)
POLLUTION_ARMS = ("clean", "polluted", "filtered", "filtered_transient")
POISSON_RATE = 1 / 500

@dataclass(frozen=True)
class Mixture:
    data: Dataset
    paths: tuple[np.ndarray, ...]
    short_count: int
    source_paths: dict

def pool_mixture(log, ep, fraction, *, count, seed):
    """Mix whole paths with exact budgets and deterministic nested prefixes."""
    if (fraction not in DOSES or log.steps != 100 or ep.steps != 10
            or log.sigma != ep.sigma or log.seed == ep.seed):
        raise ValueError("Expected paired independent LOG and EP pools at one sigma")
    sizes = (round(count * (1 - fraction)), round(count * fraction))
    indexes, paths, picked = [], [], {}
    rank_seeds = np.random.SeedSequence(seed).spawn(2)
    offset = 0
    for kind, pool, size, rng_seed in zip(("LOG", "EP"), (log, ep), sizes, rank_seeds):
        n, remainder = divmod(size, pool.steps)
        if remainder or n > pool.n_paths or len(pool.q) != pool.n_paths * pool.steps:
            raise ValueError("Dose cannot be made from the declared whole-path pools")
        rs = np.random.default_rng(rng_seed).permutation(pool.n_paths)[:n]
        indexes.append((rs[:, None] * pool.steps + np.arange(pool.steps)).ravel())
        paths.extend((offset + np.arange(size)).reshape(n, pool.steps))
        offset += size
        picked[kind] = rs.tolist()
    arrays = [np.concatenate((getattr(log, name)[indexes[0]], getattr(ep, name)[indexes[1]]))
              for name in ("q", "a", "y", "y_clean")]
    if sum(sizes) != count or count < 1:
        raise ValueError("Dose budget is inconsistent")
    length = 100 if fraction == 0. else 10
    return Mixture(Dataset(*arrays, log.sigma, seed, count // length, length),
                   tuple(paths), sizes[1], picked)

def extend_log_budget(log, extension, *, seed):
    """Keep the exact one-budget LOG path prefix and append independent paths."""
    if (log.steps != 100 or extension.steps != 100 or log.sigma != extension.sigma
            or log.seed == extension.seed or len(log.q) != len(extension.q)):
        raise ValueError("The budget extension must be a separate equal-sized LOG draw")
    arrays = [np.concatenate((getattr(log, key), getattr(extension, key)))
              for key in ("q", "a", "y", "y_clean")]
    return Dataset(*arrays, log.sigma, seed, log.n_paths + extension.n_paths, 100)

def continuous_holdout_blocks(history, *, length=100):
    """Disjoint observed blocks of one independent holdout for all four arms."""
    if history.n_paths != 1 or len(history.q) % length or history.steps != len(history.q):
        raise ValueError("Require a continuous history with exact block boundaries")
    if not np.array_equal(history.q[1:], history.y[:-1]):
        raise ValueError("Continuous holdout is not temporally adjacent")
    return Dataset(history.q, history.a, history.y, history.y_clean, history.sigma,
                   history.seed, len(history.q) // length, length)

def paired_history(plant, sigma, seed, *, count, shocks, rate=POISSON_RATE):
    """Generate controlled independent streams shared by clean/noisy histories."""
    if count < 1 or sigma <= 0 or rate <= 0:
        raise ValueError("Need a nonempty excited history and positive event rate")
    initial, exciting, noise, arrivals, magnitude = map(
        np.random.default_rng, np.random.SeedSequence(seed).spawn(5))
    state = plant.initial_states(initial, 1)[0]
    excitation = sigma * action_scale(plant) * exciting.standard_normal((count, len(plant.R)))
    process = process_scale(plant) * noise.standard_normal((count, len(plant.Q)))
    events = arrivals.poisson(rate, size=count)
    shock = magnitude.standard_normal(process.shape) @ np.linalg.cholesky(plant.sigma0).T
    q, y, clean = np.empty_like(process), np.empty_like(process), np.empty_like(process)
    a = np.empty_like(excitation)
    for t in range(count):
        control = plant.k_old @ state + excitation[t]
        target = plant.true_step(state, control)
        added = np.sqrt(events[t]) * shock[t] if shocks else 0.
        q[t], a[t], clean[t], y[t] = state, control, target, target + process[t] + added
        state = y[t]
    return Dataset(q, a, y, clean, sigma, seed, 1, count), np.flatnonzero(events) if shocks else np.empty(0, dtype=int)

def history_rows(data, *, arm, seed, count):
    """Select a fixed number of rows from observed arrays only."""
    if arm not in POLLUTION_ARMS or count <= 0:
        raise ValueError("Invalid history arm or count")
    n = len(data.q)
    order = np.random.default_rng(seed).permutation(n)
    selection = {}
    if arm in {"filtered", "filtered_transient"}:
        selection, details = observed_jump_readings(data.q, data.a, data.y, return_arrays=True)
        marked = details["marked"]
        if arm == "filtered_transient":
            # Rank fixed 10-transition observed blocks by cumulative motion.
            # Preserve the filter mask and keep the strongest available blocks
            # until the registered transition budget is reached.
            widths = np.minimum(10, n - np.arange(0, n, 10))
            score = np.add.reduceat(np.linalg.norm(data.y - data.q, axis=1), np.arange(0, n, 10)) / widths
            ordered_blocks = np.argsort(-score, kind="stable")
            block_rank = np.empty(len(widths), dtype=int)
            block_rank[ordered_blocks] = np.arange(len(widths))
            order = order[np.argsort(block_rank[order // 10], kind="stable")]
            selection = {**selection, "transient_rule": "10-transition block mean state increment norm",
                         "blocks": len(widths), "tie_break": "chronological block, paired seeded row order"}
        order = order[~marked[order]]
    if len(order) < count:
        raise ValueError(f"{arm} supplies {len(order)} eligible rows for a {count}-row budget")
    rows = np.sort(order[:count])
    data = Dataset(data.q[rows], data.a[rows], data.y[rows], data.y_clean[rows], data.sigma,
                   seed, 0, 1)
    return data, rows, selection
