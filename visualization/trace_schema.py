"""Versioned, JSON-safe episode trace contracts.

The schema is deliberately an observation boundary: it stores values already
computed by the environment, policy, risk evaluator, and decision gate. It
never calls those components or derives replacement algorithm outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping
import json
import math

NOT_AVAILABLE = "not_available"
TRACE_SCHEMA_VERSION = 1


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else NOT_AVAILABLE
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return str(value)


@dataclass(frozen=True)
class StepTrace:
    """One decision-time snapshot; unavailable fields are explicit."""

    timestamp: float
    episode_step: int
    ownship: Mapping[str, Any] = field(default_factory=dict)
    targets: tuple[Mapping[str, Any], ...] = ()
    target_histories: tuple[Mapping[str, Any], ...] = ()
    obstacles: tuple[Mapping[str, Any], ...] = ()
    belief: Mapping[str, Any] | str = NOT_AVAILABLE
    prediction: Mapping[str, Any] | str = NOT_AVAILABLE
    risk: Mapping[str, Any] | str = NOT_AVAILABLE
    colregs: Mapping[str, Any] | str = NOT_AVAILABLE
    action: Mapping[str, Any] | str = NOT_AVAILABLE
    outcome: Mapping[str, Any] = field(default_factory=dict)
    ground_truth: Mapping[str, Any] | str = NOT_AVAILABLE

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass
class EpisodeTrace:
    """Self-describing trace suitable for JSONL/JSON archival."""

    seed: int
    scenario_id: str = NOT_AVAILABLE
    behavior_family: str = NOT_AVAILABLE
    episode_id: str = NOT_AVAILABLE
    oracle: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    steps: list[StepTrace] = field(default_factory=list)
    schema_version: int = TRACE_SCHEMA_VERSION

    def append(self, step: StepTrace) -> None:
        if step.episode_step < 0:
            raise ValueError("episode_step must be non-negative")
        if self.steps and step.episode_step <= self.steps[-1].episode_step:
            raise ValueError("trace steps must be strictly increasing")
        self.steps.append(step)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["steps"] = [step.to_dict() for step in self.steps]
        return _json_safe(payload)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "EpisodeTrace":
        payload = json.loads(text)
        if payload.get("schema_version") != TRACE_SCHEMA_VERSION:
            raise ValueError("unsupported episode trace schema version")
        steps = [StepTrace(**item) for item in payload.pop("steps", [])]
        result = cls(**payload, steps=[])
        for step in steps:
            result.append(step)
        return result
