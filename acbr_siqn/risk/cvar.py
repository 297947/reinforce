"""Empirical upper-tail cost CVaR for short-horizon Phase 4 risk."""

from __future__ import annotations

import math

import numpy as np


def upper_tail_cost_cvar(cost_samples: np.ndarray, beta: float) -> float:
    """Average the largest empirical `(1-beta)` cost mass."""

    samples = np.asarray(cost_samples, dtype=np.float64).reshape(-1)
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("cost_samples must be finite and non-empty")
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    count = max(1, int(math.ceil((1.0 - beta) * samples.size)))
    partition = np.partition(samples, samples.size - count)
    value = float(partition[-count:].mean())
    if not math.isfinite(value):
        raise FloatingPointError("upper-tail cost CVaR is not finite")
    return value
