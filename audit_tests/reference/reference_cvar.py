"""Independent empirical upper-tail cost CVaR."""

import math
import numpy as np


def upper_tail_cvar(samples: np.ndarray, beta: float) -> float:
    values = np.sort(np.asarray(samples, dtype=np.float64).reshape(-1))
    count = max(1, int(math.ceil((1.0 - beta) * values.size)))
    return float(values[-count:].mean())

