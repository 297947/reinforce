"""Numerical boundary validation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def require_finite(name: str, values: float | Iterable[float]) -> None:
    """Raise a clear error if a public numerical boundary contains NaN/Inf."""

    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise FloatingPointError(f"{name} contains NaN or infinite values")
