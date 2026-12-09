"""Runtime-independent controls for comparable ranking and validation trials."""

import math
from dataclasses import asdict, dataclass
from itertools import product

from recsys.als_config import ALSConfig


@dataclass(frozen=True)
class RankingConfig:
    """Bound ranking cost explicitly instead of silently truncating candidates.

    Every selected user is scored against all training movies, excluding history.
    The user limit is a deterministic sample of relevant holdout users, not a
    claim that the ranking metrics describe every user in the dataset.
    """

    k: int = 10
    threshold: float = 4.0
    user_limit: int = 100
    max_pairs: int = 10_000_000
    seed: int = 42

    def validate(self):
        for name, value, low, high in (("k", self.k, 1, 100),
                                       ("user_limit", self.user_limit, 1, 10_000),
                                       ("max_pairs", self.max_pairs, 1, 100_000_000),
                                       ("seed", self.seed, 0, 2**31 - 1)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer between {low} and {high}")
        if not math.isfinite(self.threshold) or not 0.5 <= self.threshold <= 5:
            raise ValueError("threshold must be finite and between 0.5 and 5")

    def as_dict(self):
        return asdict(self)


def trial_grid(engine, ranks, regularizations=None, iterations=10, blocks=4, seed=42):
    """Return a stable, bounded grid; never generate a random train/test split."""
    if engine not in ("svd", "als"):
        raise ValueError("engine must be svd or als")
    ranks = list(ranks)
    if not ranks or len(set(ranks)) != len(ranks):
        raise ValueError("Provide a nonempty rank list without duplicates")
    maximum = 128 if engine == "svd" else 256
    if any(type(rank) is not int or not 1 <= rank <= maximum for rank in ranks):
        raise ValueError(f"ranks must be integers between 1 and {maximum}")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed must be a nonnegative signed 32-bit integer")
    if engine == "svd":
        if regularizations is not None:
            raise ValueError("regularizations apply only to ALS")
        grid = [{"rank": rank, "seed": seed} for rank in sorted(ranks)]
    else:
        values = list(regularizations) if regularizations is not None else [0.05, 0.1]
        if not values or any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("regularizations must be a nonempty list of finite positive values")
        if len(set(values)) != len(values):
            raise ValueError("regularizations must not contain duplicates")
        grid = [ALSConfig(rank, iterations, value, seed, blocks).as_dict()
                for rank, value in product(sorted(ranks), sorted(values))]
        for options in grid:
            ALSConfig(**options).validate()
    if len(grid) > 12:
        raise ValueError("Experiment is limited to 12 trials; reduce the parameter grid")
    return grid


def select_trial(trials, objective):
    """Use validation only; tie-break by stable trial ID, never by test scores."""
    if objective not in ("rmse", "precision_at_k", "recall_at_k"):
        raise ValueError("Unknown experiment objective")
    eligible = [trial for trial in trials if isinstance(trial["metrics"].get(objective), (int, float))
                and math.isfinite(trial["metrics"][objective])]
    if not eligible:
        raise ValueError(f"No trial has a finite validation {objective}; check relevance and holdout data")
    direction = 1 if objective == "rmse" else -1
    return min(eligible, key=lambda trial: (direction * trial["metrics"][objective], trial["trial_id"]))
