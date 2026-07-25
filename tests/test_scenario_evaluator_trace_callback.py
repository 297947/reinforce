from __future__ import annotations

from visualization.trace_callback import TraceStepPayload


def test_trace_payload_is_separated_and_detached() -> None:
    payload = TraceStepPayload(
        episode_step=0, timestamp=0.0,
        pre_decision_state={"ownship": {"state": [0.0, 0.0]}},
        decision_outputs={"risk": {"short_term_cvar": [0.0] }},
        executed_command={"requested_action": 1},
        post_step_state={"outcome": {"actual_safety_cost": 0.0}},
        geometry={"0": {"ownship_positions": [[0.0, 0.0]]}},
    )
    detached = payload.detached()
    assert detached == payload
    assert detached is not payload
    assert detached.pre_decision_state is not payload.pre_decision_state
