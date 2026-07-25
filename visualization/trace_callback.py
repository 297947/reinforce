"""Immutable callback payloads for the formal evaluator observation boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Callable
import copy


@dataclass(frozen=True)
class TraceStepPayload:
    """Separated pre-decision, decision, execution, and post-step data."""

    episode_step: int
    timestamp: float
    pre_decision_state: Mapping[str, Any]
    decision_outputs: Mapping[str, Any]
    executed_command: Mapping[str, Any]
    post_step_state: Mapping[str, Any]
    geometry: Mapping[str, Any]
    ground_truth: Mapping[str, Any] | str = "not_available"

    def detached(self) -> "TraceStepPayload":
        """Return a copy so callback code cannot retain live run objects."""
        return copy.deepcopy(self)


TraceCallback = Callable[[TraceStepPayload], None]
