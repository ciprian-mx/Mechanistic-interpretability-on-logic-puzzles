"""Small, tested statistics helpers shared by all experiments.

The main score is the AUC. For a lens reading it answers: "take one random puzzle
of each kind; how often does the reading rank them the right way round?"
50% is a coin flip and 100% is perfect. Unlike accuracy at a fixed threshold, it
does not change when a layer shifts all readings up or down together, which is
exactly what the layers of Qwen3.5-4B do.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def auc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray | float:
    """AUC of ``scores`` for separating labels 1 from labels 0 (ties count half).

    ``scores`` is ``[n]`` or ``[n, n_columns]``; with columns, one AUC per column.
    Returns NaN when only one kind of label is present.
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return np.full(scores.shape[1:], np.nan) if scores.ndim > 1 else float("nan")
    ranks = stats.rankdata(scores, axis=0)
    result = (ranks[labels].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return result if scores.ndim > 1 else float(result)


def auc_with_ci(scores: np.ndarray, labels: np.ndarray, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """AUC per column with a 95% bootstrap interval over puzzles: ``auc, low, high``."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels).astype(bool)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(labels), len(labels))
        samples.append(auc(scores[rows], labels[rows]))
    samples = np.array(samples)
    usable = samples[~np.isnan(samples).any(axis=1)]
    low, high = (
        np.percentile(usable, [2.5, 97.5], axis=0) if len(usable) else np.full((2, scores.shape[1]), np.nan)
    )
    return pd.DataFrame({"auc": auc(scores, labels), "low": low, "high": high})


def best_layer_test(
    scores: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray | None = None,
    n_perm: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Is ANY column better than chance, after looking at all of them?

    Picking the best of 32 layers always gives something above 50%. So the best
    AUC is compared with the best AUC after shuffling the labels, many times.
    ``groups`` (e.g. chain / star) restricts the shuffling to puzzles of one kind.
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels).astype(bool)
    groups = np.zeros(len(labels), dtype=int) if groups is None else np.asarray(groups)
    rng = np.random.default_rng(seed)
    observed = auc(scores, labels)
    best = int(np.nanargmax(np.abs(observed - 0.5)))
    strength = abs(observed[best] - 0.5)
    n_as_good = 0
    for _ in range(n_perm):
        shuffled = labels.copy()
        for group in np.unique(groups):
            rows = np.flatnonzero(groups == group)
            shuffled[rows] = labels[rng.permutation(rows)]
        chance = np.nanmax(np.abs(auc(scores, shuffled) - 0.5))
        n_as_good += int(chance >= strength - 1e-12)
    return {
        "best_column": best,
        "auc": float(observed[best]),
        "p_value": (n_as_good + 1) / (n_perm + 1),
    }


def bootstrap_ci(
    values: np.ndarray | Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(estimate, low, high)`` from a percentile bootstrap; NaNs are dropped."""
    data = np.asarray(values, dtype=float)
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = data[rng.integers(0, len(data), size=(n_boot, len(data)))]
    values_per_sample = np.apply_along_axis(stat_fn, 1, samples)
    low, high = np.quantile(values_per_sample, [(1 - ci) / 2, (1 + ci) / 2])
    return float(stat_fn(data)), float(low), float(high)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean of the F1 scores of "yes" and "no" (the official PART score)."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    scores = []
    for kind in (0, 1):
        hits = int(np.sum((y_true == kind) & (y_pred == kind)))
        total = int(np.sum(y_true == kind) + np.sum(y_pred == kind))
        scores.append(2 * hits / total if total else 0.0)
    return float(np.mean(scores))


@dataclass(frozen=True)
class SignFlipResult:
    """Outcome of ``sign_flip_test``; the arrays have one entry per test."""

    t: np.ndarray  # mean effect divided by its standard error
    p: np.ndarray  # corrected for the number of tests
    critical_t: float  # |t| above this is significant at 5%, corrected

    @property
    def positive(self) -> np.ndarray:
        """Significant and in the positive direction."""
        return (self.p < 0.05) & (self.t > 0)

    @property
    def negative(self) -> np.ndarray:
        """Significant and in the negative direction."""
        return (self.p < 0.05) & (self.t < 0)


def t_values(effects: np.ndarray) -> np.ndarray:
    """Mean / standard error over the first axis (0 where nothing varies)."""
    mean = effects.mean(axis=0)
    error = effects.std(axis=0, ddof=1) / np.sqrt(len(effects))
    return np.divide(mean, error, out=np.zeros_like(mean), where=error > 1e-12)


def sign_flip_test(effects: np.ndarray, n_perm: int = 5000, seed: int = 0) -> SignFlipResult:
    """Test whether each mean effect differs from zero.

    ``effects`` is ``[n_families, ...]``. If there is no effect, a family's effects
    could just as well have the opposite sign. So the signs of whole families are
    flipped at random, and every test is compared with the largest |t| that any of
    the tests reaches by chance. The p-values are therefore already corrected for
    looking at many steps and layers at once.
    """
    effects = np.asarray(effects, dtype=float)
    n = len(effects)
    if n < 2:
        raise ValueError("Need at least two families for a test.")
    observed = t_values(effects)
    flat = effects.reshape(n, -1)
    mean_square = (flat**2).mean(axis=0)

    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, n))
    means = signs @ flat / n
    errors = np.sqrt(np.maximum(mean_square - means**2, 0) / (n - 1))
    flipped = np.divide(means, errors, out=np.zeros_like(means), where=errors > 1e-12)
    chance = np.sort(np.abs(flipped).max(axis=1))
    n_as_large = n_perm - np.searchsorted(chance, np.abs(observed) - 1e-9, side="left")
    return SignFlipResult(
        t=observed,
        p=(n_as_large + 1) / (n_perm + 1),
        critical_t=float(np.quantile(chance, 0.95)),
    )


@dataclass(frozen=True)
class SlopeResult:
    """Outcome of ``slope_test``; the arrays have one entry per test."""

    slope: np.ndarray  # change of the effect per unit of x
    p: np.ndarray  # corrected for the number of tests


def slope_test(x: np.ndarray, effects: np.ndarray, n_perm: int = 5000, seed: int = 0) -> SlopeResult:
    """Test whether each effect depends on ``x``, a number that every family has.

    ``effects`` is ``[n_families, ...]``. If an effect has nothing to do with ``x``, the
    values of ``x`` could just as well belong to other families. So they are shuffled, and
    every correlation is compared with the strongest one that any of the tests reaches by
    chance. The p-values are therefore already corrected for the number of tests.
    """
    x, effects = np.asarray(x, dtype=float), np.asarray(effects, dtype=float)
    n, shape = len(effects), effects.shape[1:]
    if n < 3:
        raise ValueError("Need at least three families for a slope.")
    x = x - x.mean()
    flat = effects.reshape(n, -1)
    flat = flat - flat.mean(axis=0)
    if x @ x < 1e-12:
        return SlopeResult(np.zeros(shape), np.ones(shape))
    size = np.sqrt((flat**2).sum(axis=0))

    def strength(rows: np.ndarray) -> np.ndarray:
        """|correlation|, up to a constant that is the same for every shuffle."""
        product = np.abs(rows @ flat)
        return np.divide(product, size, out=np.zeros_like(product), where=size > 1e-12)

    rng = np.random.default_rng(seed)
    chance = np.sort(strength(np.stack([rng.permutation(x) for _ in range(n_perm)])).max(axis=1))
    n_as_large = n_perm - np.searchsorted(chance, strength(x) - 1e-9, side="left")
    return SlopeResult(
        slope=(x @ flat / (x @ x)).reshape(shape),
        p=((n_as_large + 1) / (n_perm + 1)).reshape(shape),
    )


def first_lasting(flags: Sequence[bool], min_run: int = 3) -> int | None:
    """Index of the first True that lasts for ``min_run`` places, or until the end; else None."""
    run = 0
    for index, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run == min_run:
            return index - min_run + 1
    return len(flags) - run if run else None
