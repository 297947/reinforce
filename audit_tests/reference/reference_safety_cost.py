"""Independent F19 realized one-step safety cost."""

import numpy as np


def actual_safety_cost(collision: float, domain_distance: float, dcpa: float, tcpa: float, collision_weight: float, domain_weight: float, cpa_weight: float, dcpa_safe: float, tcpa_max: float) -> float:
    domain = max(1.0 - float(domain_distance), 0.0) ** 2
    cpa = (max(1.0 - float(dcpa) / dcpa_safe, 0.0) ** 2) if 0.0 < tcpa < tcpa_max else 0.0
    return float(collision_weight * collision + domain_weight * domain + cpa_weight * cpa)


def quantile_huber_mean(
    predicted: np.ndarray,
    target: np.ndarray,
    taus: np.ndarray,
    kappa: float,
) -> float:
    """Independent F21 double-mean quantile-Huber objective."""

    prediction = np.asarray(predicted, dtype=np.float64)[..., 0]
    target_values = np.asarray(target, dtype=np.float64)[..., 0]
    fractions = np.asarray(taus, dtype=np.float64)[..., 0]
    error = target_values[:, None, :] - prediction[:, :, None]
    absolute = np.abs(error)
    huber = np.where(
        absolute <= kappa,
        0.5 * error**2,
        kappa * (absolute - 0.5 * kappa),
    )
    indicator = (error < 0.0).astype(np.float64)
    weights = np.abs(fractions[:, :, None] - indicator)
    return float(np.mean(weights * huber / kappa))
