"""Coverage and bounds for independent Phase 1 target behaviors."""

from __future__ import annotations

from acbr_siqn.environment.target_behaviors import (
    BehaviorContext,
    TargetBehaviorKind,
    create_target_behavior,
)


MAX_ACCELERATION = 0.3
MAX_YAW_RATE = 0.35


def _context(step_index: int) -> BehaviorContext:
    return BehaviorContext(
        step_index=step_index,
        target_position=(10.0, 0.0),
        target_velocity=(-1.0, 0.0),
        target_heading=3.141592653589793,
        target_speed=1.0,
        ownship_position=(0.0, 0.0),
        ownship_velocity=(1.0, 0.0),
        ownship_heading=0.0,
    )


def test_required_behavior_library_is_complete_and_bounded() -> None:
    assert {
        "CV",
        "CA_POSITIVE",
        "CA_NEGATIVE",
        "CT_LEFT",
        "CT_RIGHT",
        "COLREGS_COMPLIANT",
        "DELAYED_COMPLIANCE",
        "NON_COOPERATIVE",
        "SUDDEN_SWITCH",
        "UNSEEN_TEST_BEHAVIOR",
    }.issubset({item.value for item in TargetBehaviorKind})
    for kind in TargetBehaviorKind:
        parameters = {}
        if kind is TargetBehaviorKind.SUDDEN_SWITCH:
            parameters = {"switch_step": 2, "after_behavior": "CT_RIGHT"}
        policy = create_target_behavior(
            kind, MAX_ACCELERATION, MAX_YAW_RATE, parameters
        )
        for step_index in range(12):
            command = policy.command(_context(step_index))
            assert abs(command.acceleration) <= MAX_ACCELERATION + 1e-12
            assert abs(command.yaw_rate) <= MAX_YAW_RATE + 1e-12


def test_delayed_compliance_and_sudden_switch_have_temporal_behavior() -> None:
    delayed = create_target_behavior(
        "DELAYED_COMPLIANCE",
        MAX_ACCELERATION,
        MAX_YAW_RATE,
        {"delay_steps": 3},
    )
    assert delayed.command(_context(0)).yaw_rate == 0.0
    assert delayed.command(_context(3)).yaw_rate < 0.0

    sudden = create_target_behavior(
        "SUDDEN_SWITCH",
        MAX_ACCELERATION,
        MAX_YAW_RATE,
        {"switch_step": 2, "after_behavior": "CT_RIGHT"},
    )
    assert sudden.command(_context(1)).yaw_rate == 0.0
    assert sudden.command(_context(2)).yaw_rate < 0.0


def test_unseen_behavior_is_an_explicit_different_generator() -> None:
    unseen = create_target_behavior(
        "UNSEEN_TEST_BEHAVIOR", MAX_ACCELERATION, MAX_YAW_RATE
    )
    first = unseen.command(_context(0))
    later = unseen.command(_context(5))
    assert first != later
