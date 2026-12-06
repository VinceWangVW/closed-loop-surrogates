"""Cluster-level statistics for E10's planned analyses."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import permutations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta, binom, rankdata

TIE = 1e-10
REPLICATES = 2000
BOOTSTRAP_SEED = 10100031
SIGMA_PERMUTATIONS = 19999
SIGMA_SEED = 10100032


def balanced_accuracy(labels, predictions):
    labels, predictions = np.asarray(labels, dtype=bool), np.asarray(predictions, dtype=bool)
    if labels.shape != predictions.shape or not labels.any() or labels.all():
        return None
    return float(np.mean([np.mean(predictions[labels]), np.mean(~predictions[~labels])]))


def precision_upper(events, total):
    if not 0 <= events <= total or total <= 0:
        return None
    return 1. if events == total else float(beta.ppf(.95, events + 1, total - events))


def rank_pairwise(positive, negative):
    positive, negative = np.asarray(positive), np.sort(negative)
    below = np.searchsorted(negative, positive - TIE, side="right")
    within = np.searchsorted(negative, positive + TIE, side="left") - below
    # Equal infinite scores can represent readings that explicitly abstain.
    infinite_positive = np.isposinf(positive)
    infinite_negative = np.isneginf(positive)
    below[infinite_positive] = np.count_nonzero(~np.isposinf(negative))
    within[infinite_positive] = np.count_nonzero(np.isposinf(negative))
    below[infinite_negative] = 0
    within[infinite_negative] = np.count_nonzero(np.isneginf(negative))
    return float(below.sum() + .5 * within.sum())


def stratified_auc(rows, field, *, label="harmful", layer=("platform", "backbone", "tier")):
    groups = defaultdict(list)
    for row in rows:
        if row.get("design_failed") is not True and row.get(label) is not None and row.get(field) is not None:
            groups[tuple(row[k] for k in layer)].append((row[field], row[label]))
    pairs, wins, mixed = 0, 0., 0
    for values in groups.values():
        yes = [x for x, relevant in values if relevant]
        no = [x for x, relevant in values if not relevant]
        if yes and no:
            pairs += len(yes) * len(no)
            mixed += 1
            wins += rank_pairwise(yes, no)
    return {"auc": wins / pairs if pairs else None, "n_pairs": pairs, "mixed_layers": mixed}


def cluster_resamples(rows, *, strata=("platform", "tier"), seed=BOOTSTRAP_SEED,
                      replicates=REPLICATES):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[tuple(row[field] for field in strata)][row["cluster_id"]].append(row)
    clusters = [tuple(groups[key][c] for c in sorted(groups[key])) for key in sorted(groups)]
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        yield [row for population in clusters for j in rng.integers(0, len(population), len(population))
               for row in population[j]]


def percentile_ci(draws):
    finite = [x for x in draws if x is not None and np.isfinite(x)]
    return tuple(np.quantile(finite, [.025, .975])) if finite else (None, None)


def exact_sign(differences):
    diffs = np.asarray(differences)
    yes, no = int((diffs >= TIE).sum()), int((diffs <= -TIE).sum())
    return {"p": float(binom.sf(yes - 1, yes + no, .5)) if yes + no else None,
            "n": yes + no, "positive": yes, "negative": no,
            "ties": len(diffs) - yes - no}


def exact_signed_sum(differences):
    """Exact paired randomization using two subsets of at most 16 signs at n=32."""
    d = np.asarray(differences, dtype=float)
    if not len(d) or len(d) > 32 or not np.isfinite(d).all():
        raise ValueError("Expected 1–32 finite paired differences")

    def signed(values):
        sums = np.zeros(1)
        for value in values:
            sums = np.concatenate((sums + value, sums - value))
        return sums

    halves = np.array_split(d, 2)
    x, y = signed(halves[0]), np.sort(signed(halves[1]))
    above = int(np.sum(len(y) - np.searchsorted(y, np.sum(d) - x - TIE, side="left")))
    return {"p": above / (1 << len(d)), "n": len(d), "observed": float(np.sum(d)),
            "permutations": 1 << len(d), "extreme": above}


def _tied_ranks(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    first = np.r_[True, np.diff(values[order]) >= TIE]
    indices = np.empty(len(values), dtype=int)
    indices[order] = np.cumsum(first)
    return rankdata(indices, method="average")


def exact_page(rows):
    """Exact convolution of the 4! within-cluster Page scores, retaining ties."""
    rows = np.asarray(rows, dtype=float)
    if len(rows) == 0 or rows.ndim != 2 or rows.shape[1] != 4 or not np.isfinite(rows).all():
        raise ValueError("Expected finite paired four-dose scores")
    weights = np.arange(1, 5)
    observed, distribution = 0, Counter({0: 1})
    for values in rows:
        ranks = np.asarray(2 * _tied_ranks(values), dtype=int)
        observed += int(ranks @ weights)
        population = Counter(int(np.array(p) @ weights) for p in permutations(ranks))
        combined = Counter()
        for left, lc in distribution.items():
            for right, rc in population.items():
                combined[left + right] += lc * rc
        distribution = combined
    extreme = sum(count for score, count in distribution.items() if score >= observed)
    total = 24**len(rows)
    return {"p": extreme / total, "n": len(rows), "observed": observed / 2,
            "permutations": total, "extreme": extreme}


def sigma_trend(scores, bands, *, seed=SIGMA_SEED, replicates=SIGMA_PERMUTATIONS):
    """Cluster permutation for the four LOG strata, preserving tier counts."""
    scores, bands = np.asarray(scores, dtype=float), np.asarray(bands)
    i, j = np.triu_indices(len(scores), k=1)
    differences = scores[j] - scores[i]
    direction = np.where(np.abs(differences) < TIE, 0, np.sign(differences))

    def statistic(labels):
        return int(np.sum(direction * np.sign(labels[j] - labels[i])))

    observed = statistic(bands)
    rng = np.random.default_rng(seed)
    extreme = 1 + sum(statistic(rng.permutation(bands)) >= observed for _ in range(replicates))
    return {"p": extreme / (replicates + 1), "n": len(scores),
            "observed": observed, "replicates": replicates, "seed": seed}


def order_interval(values):
    x = sorted(v for v in values if v is not None and np.isfinite(v))
    if len(x) != 8:
        return None, None
    return x[1], x[-2]


class OrdinalConvergenceError(RuntimeError):
    """The required proportional-odds model did not converge."""


def ordinal_fit(x, labels, *, ridge=1e-4):
    """Weighted proportional-odds fit with fold-local scales and label support."""
    x, y = np.asarray(x, dtype=float), np.asarray(labels, dtype=int)
    classes, indices, counts = np.unique(y, return_inverse=True, return_counts=True)
    dim = x.shape[1]
    scale = np.where(x.std(axis=0) > 1e-12, x.std(axis=0), 1.)
    mean = x.mean(axis=0)
    x = (x - mean) / scale
    if len(classes) == 1:
        return {"classes": classes, "coef": np.zeros(dim), "cut": np.empty(0), "mean": mean, "scale": scale}
    weights = 1 / counts[indices]

    def split(theta):
        cuts = np.cumsum(np.r_[theta[dim], np.logaddexp(0, theta[dim + 1:]) + 1e-8])
        return theta[:dim], cuts

    def cost(theta):
        coefficient, cuts = split(theta)
        p = _ordinal_probability(x @ coefficient, cuts)
        log_likelihood = np.log(np.maximum(p[np.arange(len(x)), indices], 1e-15))
        regularizer = .5 * ridge * np.dot(theta, theta)
        return -np.average(log_likelihood, weights=weights) + regularizer

    result = minimize(cost, np.zeros(dim + len(classes) - 1), method="L-BFGS-B",
                      options={"maxiter": 1000, "ftol": 1e-10})
    if not result.success or not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise OrdinalConvergenceError(f"序数回归未收敛 ({result.message})")
    coefficient, cuts = split(result.x)
    return {"classes": classes, "coef": coefficient, "cut": cuts, "mean": mean, "scale": scale}


def _ordinal_probability(location, cuts):
    cumulative = expit(cuts - location[:, None])
    padded = np.column_stack((np.zeros(len(location)), cumulative, np.ones(len(location))))
    return np.diff(padded, axis=1)


def ordinal_predict(fit, x):
    location = (np.asarray(x) - fit["mean"]) / fit["scale"] @ fit["coef"]
    p = _ordinal_probability(location, fit["cut"])
    return fit["classes"][p.argmax(axis=1)], location
