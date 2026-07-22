"""Independent F12-F15 short-horizon risk distribution."""

import numpy as np


def single_target(domain_distance: np.ndarray, collision: np.ndarray, lambda_domain: float, lambda_hit: float) -> np.ndarray:
    severity = np.maximum(1.0 - np.asarray(domain_distance, dtype=np.float64), 0.0)
    return lambda_domain * severity**2 + lambda_hit * np.asarray(collision, dtype=np.float64)


def logsumexp_aggregate(costs: np.ndarray, eta: float) -> np.ndarray:
    values = eta * np.asarray(costs, dtype=np.float64)
    maximum = values.max(axis=0)
    return (maximum + np.log(np.exp(values - maximum).sum(axis=0))) / eta


def static_cost(distance: np.ndarray, safe_distance: float, weight: float) -> np.ndarray:
    severity = np.maximum(1.0 - np.asarray(distance, dtype=np.float64) / safe_distance, 0.0)
    return weight * severity**2


def scenario_cost(per_step_cost: np.ndarray, gamma: float) -> np.ndarray:
    values = np.asarray(per_step_cost, dtype=np.float64)
    return np.sum(values * gamma ** np.arange(values.shape[-1]), axis=-1)


def collision_probability(collision_by_sample_step: np.ndarray) -> float:
    return float(np.mean(np.any(np.asarray(collision_by_sample_step, dtype=bool), axis=-1)))

