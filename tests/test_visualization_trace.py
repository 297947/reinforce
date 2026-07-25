from __future__ import annotations

import json

import pytest

from visualization.trace_recorder import TraceRecorder
from visualization.trace_schema import EpisodeTrace, NOT_AVAILABLE


class _Observation:
    ownship = (1.0, 2.0, 0.0, 1.0, 0.0, 0.0)
    goal_relative = (4.0, 0.0, 4.0, 0.0)
    targets = ()
    target_history = ()
    static_obstacles = ()
    belief_summaries = ()


def test_trace_roundtrip_and_missing_data_are_explicit() -> None:
    recorder = TraceRecorder(7, scenario_id="demo")
    recorder.record_step(episode_step=0, observation=_Observation())
    trace = EpisodeTrace.from_json(recorder.snapshot().to_json())
    assert trace.schema_version == 1
    assert trace.steps[0].belief == NOT_AVAILABLE
    assert trace.steps[0].ground_truth == NOT_AVAILABLE
    json.loads(trace.to_json())


def test_ground_truth_cannot_enter_normal_trace() -> None:
    recorder = TraceRecorder(7)
    with pytest.raises(PermissionError):
        recorder.record_step(episode_step=0, observation=_Observation(), ground_truth={"mode": "CV"})


def test_trace_step_order_is_strict() -> None:
    recorder = TraceRecorder(7)
    recorder.record_step(episode_step=1, observation=_Observation())
    with pytest.raises(ValueError):
        recorder.record_step(episode_step=1, observation=_Observation())
