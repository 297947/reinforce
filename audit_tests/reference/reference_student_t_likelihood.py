"""Independent multivariate Student-t innovation likelihood."""

import math
import numpy as np


def student_t_log_likelihood(residual: np.ndarray, scale: np.ndarray, degrees_of_freedom: float) -> float:
    e = np.asarray(residual, dtype=np.float64).reshape(-1)
    s = np.asarray(scale, dtype=np.float64)
    nu = float(degrees_of_freedom)
    sign, logdet = np.linalg.slogdet(s)
    if nu <= 0.0 or sign <= 0:
        raise ValueError("invalid Student-t parameters")
    quadratic = float(e @ np.linalg.solve(s, e))
    d = e.size
    return float(
        math.lgamma((nu + d) / 2.0)
        - math.lgamma(nu / 2.0)
        - 0.5 * (d * math.log(nu * math.pi) + logdet)
        - 0.5 * (nu + d) * math.log1p(quadratic / nu)
    )

