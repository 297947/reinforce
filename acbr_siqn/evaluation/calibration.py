"""Belief, risk, and maneuver-switch calibration utilities for Phase 7."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from acbr_siqn.belief.calibration import (
    multiclass_brier_score,
    top_label_expected_calibration_error,
)


@dataclass(frozen=True)
class CalibrationMetrics:
    """Brier score and expected calibration error from explicit labels."""

    brier_score: float
    expected_calibration_error: float
    sample_count: int


def belief_calibration(
    probabilities: np.ndarray,
    labels: Sequence[int],
    bin_count: int,
) -> CalibrationMetrics:
    """Evaluate maneuver belief calibration from explicit oracle labels."""

    probability_array = np.asarray(probabilities, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    return CalibrationMetrics(
        brier_score=multiclass_brier_score(probability_array, label_array),
        expected_calibration_error=top_label_expected_calibration_error(
            probability_array, label_array, bin_count=bin_count
        ),
        sample_count=int(label_array.size),
    )


def binary_risk_calibration(
    predicted_probability: Sequence[float],
    outcomes: Sequence[bool | int],
    bin_count: int,
) -> CalibrationMetrics:
    """Evaluate explicit binary collision-risk predictions and outcomes."""

    predicted = np.asarray(predicted_probability, dtype=np.float64)
    outcome = np.asarray(outcomes, dtype=np.int64)
    if predicted.ndim != 1 or outcome.shape != predicted.shape or predicted.size == 0:
        raise ValueError("binary calibration inputs must be aligned non-empty vectors")
    if np.any(predicted < 0.0) or np.any(predicted > 1.0) or not np.isfinite(predicted).all():
        raise ValueError("predicted probabilities must lie in [0, 1]")
    if np.any((outcome != 0) & (outcome != 1)):
        raise ValueError("binary calibration outcomes must be zero or one")
    probabilities = np.stack((1.0 - predicted, predicted), axis=1)
    return belief_calibration(probabilities, outcome, bin_count)


@dataclass(frozen=True)
class SwitchDetectionMetrics:
    """Event recall, false positives, and detection delay in decision steps."""

    recall: float
    false_positive_count: int
    mean_detection_delay: float


def switch_detection_metrics(
    true_switch_steps: Sequence[int],
    predicted_switch_probabilities: Sequence[float],
    threshold: float,
    detection_window: int,
) -> SwitchDetectionMetrics:
    """Match thresholded detections to explicit true switch times."""

    probabilities = np.asarray(predicted_switch_probabilities, dtype=np.float64)
    if probabilities.ndim != 1 or not np.isfinite(probabilities).all():
        raise ValueError("switch probabilities must be a finite vector")
    if not 0.0 <= threshold <= 1.0 or detection_window < 0:
        raise ValueError("switch threshold/window is invalid")
    detections = list(np.flatnonzero(probabilities >= threshold))
    used: set[int] = set()
    delays: list[int] = []
    for switch_step in sorted(int(item) for item in true_switch_steps):
        matching = [
            detection
            for detection in detections
            if detection not in used
            and switch_step <= detection <= switch_step + detection_window
        ]
        if matching:
            chosen = matching[0]
            used.add(chosen)
            delays.append(chosen - switch_step)
    recall = 1.0 if not true_switch_steps else len(delays) / len(true_switch_steps)
    false_positives = len(detections) - len(used)
    mean_delay = float(np.mean(delays)) if delays else 0.0
    return SwitchDetectionMetrics(recall, false_positives, mean_delay)
