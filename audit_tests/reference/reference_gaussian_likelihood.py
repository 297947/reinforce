"""Independent multivariate Gaussian innovation likelihood."""

import math
import numpy as np


def gaussian_log_likelihood(residual: np.ndarray, covariance: np.ndarray) -> float:
    e = np.asarray(residual, dtype=np.float64).reshape(-1)
    s = np.asarray(covariance, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(s)
    if sign <= 0:
        raise ValueError("covariance must be positive definite")
    return float(-0.5 * (e.size * math.log(2.0 * math.pi) + logdet + e @ np.linalg.solve(s, e)))

