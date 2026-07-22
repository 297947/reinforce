"""Delayed maneuver, non-compliance, and emergency phase tests."""

from __future__ import annotations

from acbr_siqn.colregs.encounter_classifier import (
    EncounterAssessment,
    EncounterType,
)
from acbr_siqn.colregs.phase_machine import (
    EncounterPhase,
    EncounterPhaseMachine,
    TargetComplianceEstimator,
)
from acbr_siqn.colregs.responsibility import OwnshipResponsibility
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE5_CONFIG


def _assessment() -> EncounterAssessment:
    return EncounterAssessment(
        target_id="target",
        encounter_type=EncounterType.PORT_CROSSING,
        relative_bearing=0.5,
        dcpa=1.0,
        tcpa=5.0,
    )


def _state(heading: float) -> tuple[float, float, float, float, float, float]:
    return (0.0, 0.0, heading, 1.0, 1.0, 0.0)


def test_delayed_target_maneuver_enters_noncompliance_then_recovers() -> None:
    config = load_config(PHASE5_CONFIG)["colregs"]
    estimator = TargetComplianceEstimator(config)
    machine = EncounterPhaseMachine(config)
    no_turn = estimator.estimate(
        "target", [_state(0.0), _state(0.0)], OwnshipResponsibility.STAND_ON
    )
    phases = [
        machine.update(
            _assessment(), OwnshipResponsibility.STAND_ON, no_turn
        )
        for _ in range(5)
    ]
    assert phases[0] is EncounterPhase.RESPONSIBILITY_ESTABLISHED
    assert EncounterPhase.NORMAL_MANEUVER in phases[1:4]
    assert phases[-1] is EncounterPhase.TARGET_NON_COMPLIANCE

    compliant_turn = estimator.estimate(
        "target", [_state(0.0), _state(-0.1)], OwnshipResponsibility.STAND_ON
    )
    recovered = machine.update(
        _assessment(), OwnshipResponsibility.STAND_ON, compliant_turn
    )
    assert compliant_turn.probability == 1.0
    assert recovered is EncounterPhase.NORMAL_MANEUVER


def test_persistent_wrong_way_target_remains_noncompliant() -> None:
    config = load_config(PHASE5_CONFIG)["colregs"]
    estimator = TargetComplianceEstimator(config)
    machine = EncounterPhaseMachine(config)
    wrong_way = estimator.estimate(
        "target", [_state(0.0), _state(0.1)], OwnshipResponsibility.STAND_ON
    )
    phase = EncounterPhase.NO_RISK
    for _ in range(6):
        phase = machine.update(
            _assessment(), OwnshipResponsibility.STAND_ON, wrong_way
        )
    assert wrong_way.probability == 0.0
    assert phase is EncounterPhase.TARGET_NON_COMPLIANCE


def test_emergency_and_clear_geometry_override_and_reset_phase() -> None:
    config = load_config(PHASE5_CONFIG)["colregs"]
    estimator = TargetComplianceEstimator(config)
    machine = EncounterPhaseMachine(config)
    compliance = estimator.estimate(
        "target", [_state(0.0)], OwnshipResponsibility.STAND_ON
    )
    assert machine.update(
        _assessment(), OwnshipResponsibility.STAND_ON, compliance, emergency=True
    ) is EncounterPhase.EMERGENCY
    clear = EncounterAssessment(
        "target", EncounterType.CLEAR, 0.0, 10.0, 0.0
    )
    assert machine.update(
        clear, OwnshipResponsibility.NONE, compliance
    ) is EncounterPhase.NO_RISK
