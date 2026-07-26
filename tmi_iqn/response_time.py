"""Objective and auxiliary post-maneuver response-time metrics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ResponseTimeMetrics:
    """Persistent action response and sustained safety-improvement response."""

    maneuver_trigger_step: int | None
    pre_maneuver_reference_action: int | None
    first_action_change_step: int | None
    first_action_response_time: float | None
    effective_response_step: int | None
    effective_response_time: float | None
    response_success: bool | None


def _stable_reference(steps: list[dict[str, Any]], event: int, window: int) -> int:
    start = max(0, event - max(window, 1))
    actions = [int(item["action"]) for item in steps[start:event]]
    if not actions:
        return int(steps[event]["action"])
    counts = Counter(actions)
    maximum = max(counts.values())
    tied = {action for action, count in counts.items() if count == maximum}
    return next(action for action in reversed(actions) if action in tied)


def _persistent_change(
    steps: list[dict[str, Any]], event: int, baseline: int, persistence: int
) -> list[int]:
    persistence = max(int(persistence), 1)
    candidates: list[int] = []
    for index in range(event, len(steps) - persistence + 1):
        actions = [int(item["action"]) for item in steps[index : index + persistence]]
        if all(action != baseline for action in actions) and len(set(actions)) == 1:
            candidates.append(index)
    return candidates


def _finite(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def _safety_improved(
    steps: list[dict[str, Any]],
    event: int,
    response: int,
    window: int,
    config: dict[str, Any],
) -> bool:
    end = min(len(steps), response + max(int(window), 1))
    future = steps[response:end]
    if not future:
        return False
    event_step = steps[event]
    baseline_q = float(event_step.get("maximum_closing_rate", event_step.get("q", np.nan)))
    future_q = _finite(
        [float(item.get("maximum_closing_rate", item.get("q", np.nan))) for item in future]
    )
    closing_improved = bool(
        future_q.size
        and np.isfinite(baseline_q)
        and float(future_q.min())
        <= baseline_q - float(config["minimum_closing_rate_improvement"])
    )
    baseline_los = abs(float(event_step.get("minimum_abs_los_rate", event_step.get("omega", np.nan))))
    future_los = _finite(
        [
            abs(float(item.get("minimum_abs_los_rate", item.get("omega", np.nan))))
            for item in future
        ]
    )
    los_improved = bool(
        future_los.size
        and np.isfinite(baseline_los)
        and float(future_los.max())
        >= baseline_los + float(config["minimum_los_rate_improvement"])
    )
    baseline_prediction = float(event_step.get("predicted_minimum_distance", np.nan))
    future_prediction = _finite(
        [float(item.get("predicted_minimum_distance", np.nan)) for item in future]
    )
    prediction_improved = bool(
        future_prediction.size
        and np.isfinite(baseline_prediction)
        and float(future_prediction.max())
        >= baseline_prediction
        + float(config["minimum_predicted_distance_improvement"])
    )
    before_start = max(0, event - max(int(window), 2))
    before_distance = _finite(
        [float(item.get("minimum_distance", np.nan)) for item in steps[before_start : event + 1]]
    )
    after_distance = _finite(
        [float(item.get("minimum_distance", np.nan)) for item in future]
    )
    trend_improved = False
    if before_distance.size >= 2 and after_distance.size >= 2:
        before_slope = float(np.polyfit(np.arange(before_distance.size), before_distance, 1)[0])
        after_slope = float(np.polyfit(np.arange(after_distance.size), after_distance, 1)[0])
        trend_improved = after_slope >= before_slope + float(
            config["minimum_distance_trend_improvement"]
        )
    return closing_improved or los_improved or prediction_improved or trend_improved


def compute_response_time(
    steps: list[dict[str, Any]],
    event: int | None,
    decision_dt: float,
    config: dict[str, Any],
) -> ResponseTimeMetrics:
    """Measure response without treating risk-alpha changes as policy actions."""

    if event is None or event < 0 or event >= len(steps):
        return ResponseTimeMetrics(None, None, None, None, None, None, None)
    baseline = _stable_reference(
        steps, event, int(config.get("pre_maneuver_reference_window_steps", 4))
    )
    candidates = _persistent_change(
        steps,
        event,
        baseline,
        int(config["minimum_persistent_action_steps"]),
    )
    first = candidates[0] if candidates else None
    effective = next(
        (
            index
            for index in candidates
            if _safety_improved(
                steps,
                event,
                index,
                int(config["effective_response_window_steps"]),
                config,
            )
        ),
        None,
    )
    return ResponseTimeMetrics(
        maneuver_trigger_step=int(event),
        pre_maneuver_reference_action=baseline,
        first_action_change_step=first,
        first_action_response_time=(
            None if first is None else (first - event) * float(decision_dt)
        ),
        effective_response_step=effective,
        effective_response_time=(
            None if effective is None else (effective - event) * float(decision_dt)
        ),
        response_success=effective is not None,
    )
