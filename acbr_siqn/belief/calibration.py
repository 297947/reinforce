"""Small deterministic calibration metrics for Phase 3 belief tests."""

from __future__ import annotations

import numpy as np


def _validated_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError("probabilities must have shape (samples, modes)")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("probabilities must be finite and non-negative")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1.0e-8):
        raise ValueError("every probability row must sum to one")
    return values


def multiclass_brier_score(
    probabilities: np.ndarray, labels: np.ndarray
) -> float:
    """Return the mean squared probability error across all maneuver modes."""

    values = _validated_probabilities(probabilities)
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (values.shape[0],):
        raise ValueError("one integer label is required for every sample")
    if np.any(labels < 0) or np.any(labels >= values.shape[1]):
        raise ValueError("calibration labels are outside the mode range")
    targets = np.zeros_like(values)
    targets[np.arange(values.shape[0]), labels] = 1.0
    score = float(np.mean(np.sum((values - targets) ** 2, axis=1)))
    if not np.isfinite(score):
        raise FloatingPointError("Brier score is not finite")
    return score


def top_label_expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, bin_count: int = 10
) -> float:
    """Return top-label ECE using fixed confidence bins."""

    values = _validated_probabilities(probabilities)
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (values.shape[0],):
        raise ValueError("one integer label is required for every sample")
    if np.any(labels < 0) or np.any(labels >= values.shape[1]):
        raise ValueError("calibration labels are outside the mode range")
    if bin_count <= 0:
        raise ValueError("bin_count must be positive")
    predictions = values.argmax(axis=1)
    confidence = values.max(axis=1)
    correct = predictions == labels
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    error = 0.0
    for index in range(bin_count):
        if index == bin_count - 1:
            selected = (confidence >= edges[index]) & (
                confidence <= edges[index + 1]
            )
        else:
            selected = (confidence >= edges[index]) & (
                confidence < edges[index + 1]
            )
        if np.any(selected):
            error += float(selected.mean()) * abs(
                float(correct[selected].mean()) - float(confidence[selected].mean())
            )
    return float(error)
