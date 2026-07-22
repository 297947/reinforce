"""Independent duration propagation, Bayesian posterior and mixture moments."""

import numpy as np


def duration_transition(
    durations: np.ndarray,
    nominal_stay: float,
    unknown_stay: float,
    strength: float,
    time_constant: float,
    maximum_stay: float,
    unknown_entry_weight: float,
    probability_floor: float,
) -> np.ndarray:
    d = np.asarray(durations, dtype=np.float64)
    count = d.size
    unknown = count - 1
    result = np.zeros((count, count), dtype=np.float64)
    for source in range(count):
        base = unknown_stay if source == unknown else nominal_stay
        bonus = strength * (1.0 - np.exp(-max(0.0, d[source] - 1.0) / time_constant))
        stay = min(maximum_stay, base + bonus)
        weights = np.ones(count, dtype=np.float64)
        weights[source] = 0.0
        if source != unknown:
            weights[unknown] = unknown_entry_weight
        weights /= weights.sum()
        result[source, source] = stay
        result[source] += (1.0 - stay) * weights
    result = np.maximum(result, probability_floor)
    return result / result.sum(axis=1, keepdims=True)


def belief_update(previous: np.ndarray, transition: np.ndarray, likelihood: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    prior = np.asarray(transition, dtype=np.float64).T @ np.asarray(previous, dtype=np.float64)
    unnormalized = np.asarray(likelihood, dtype=np.float64) * prior
    return prior, unnormalized / unnormalized.sum()


def mixture_moments(probabilities: np.ndarray, means: np.ndarray, covariances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probabilities, dtype=np.float64)
    mu = np.sum(p[:, None] * np.asarray(means, dtype=np.float64), axis=0)
    covariance = np.zeros_like(np.asarray(covariances, dtype=np.float64)[0])
    for weight, mean, within in zip(p, means, covariances):
        delta = np.asarray(mean, dtype=np.float64) - mu
        covariance += weight * (within + np.outer(delta, delta))
    return mu, covariance

