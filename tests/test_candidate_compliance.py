"""F29 candidate-action-conditioned future COLREGs compliance tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.colregs.candidate_compliance import CandidateComplianceEvaluator
from acbr_siqn.colregs.phase_machine import EncounterPhase
from acbr_siqn.colregs.responsibility import OwnshipResponsibility
from acbr_siqn.risk.candidate_rollout import OwnshipTrajectory
from acbr_siqn.risk.target_sampler import TargetTrajectorySamples
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE5_CONFIG


def _ownship(y_positions: np.ndarray) -> OwnshipTrajectory:
    steps = len(y_positions)
    return OwnshipTrajectory(
        action_index=0,
        positions=np.column_stack((np.arange(steps, dtype=float), y_positions)),
        headings=np.zeros(steps),
        speeds=np.ones(steps),
        velocities=np.column_stack((np.ones(steps), np.zeros(steps))),
    )


def _target(headings: np.ndarray, y_positions: np.ndarray) -> TargetTrajectorySamples:
    samples, steps = headings.shape
    x_positions = np.broadcast_to(
        np.linspace(2.0, 6.0, steps), (samples, steps)
    )
    return TargetTrajectorySamples(
        target_id="target_0",
        mode_indices=np.zeros((samples, steps), dtype=np.int64),
        positions=np.stack(
            (x_positions, np.broadcast_to(y_positions, (samples, steps))), axis=2
        ),
        headings=headings,
        speeds=np.ones((samples, steps)),
        collision_radius=0.8,
    )


def test_f29_stand_on_probability_uses_target_turn_direction_and_timing() -> None:
    config = load_config(PHASE5_CONFIG)
    evaluator = CandidateComplianceEvaluator(config["colregs"])
    ownship = _ownship(np.zeros(5))
    early_starboard = _target(
        np.array([[0.0, -0.2, -0.3, -0.3, -0.3], [0.0, -0.2, -0.3, -0.3, -0.3]]),
        np.array([1.0, 1.5, 2.5, 4.0, 6.0]),
    )
    late_port = _target(
        np.array([[0.0, 0.0, 0.0, 0.2, 0.3], [0.0, 0.0, 0.0, 0.2, 0.3]]),
        np.ones(5),
    )

    compliant = evaluator.evaluate(
        ownship,
        early_starboard,
        OwnshipResponsibility.STAND_ON,
        EncounterPhase.NORMAL_MANEUVER,
    )
    noncompliant = evaluator.evaluate(
        ownship,
        late_port,
        OwnshipResponsibility.STAND_ON,
        EncounterPhase.NORMAL_MANEUVER,
    )

    assert compliant == 1.0
    assert noncompliant == 0.0


def test_f29_probability_uses_candidate_ownship_trajectory_and_phase() -> None:
    config = load_config(PHASE5_CONFIG)
    evaluator = CandidateComplianceEvaluator(config["colregs"])
    target = _target(np.full((2, 5), 0.2), np.ones(5))
    conflict_candidate = _ownship(np.zeros(5))
    separating_candidate = _ownship(np.linspace(0.0, -8.0, 5))

    conflict = evaluator.evaluate(
        conflict_candidate,
        target,
        OwnshipResponsibility.STAND_ON,
        EncounterPhase.NORMAL_MANEUVER,
    )
    separating = evaluator.evaluate(
        separating_candidate,
        target,
        OwnshipResponsibility.STAND_ON,
        EncounterPhase.NORMAL_MANEUVER,
    )
    no_risk = evaluator.evaluate(
        conflict_candidate,
        target,
        OwnshipResponsibility.STAND_ON,
        EncounterPhase.NO_RISK,
    )

    assert conflict == 0.0
    assert separating == 1.0
    assert no_risk == 1.0


def test_f29_give_way_requires_target_to_stand_on_during_conflict() -> None:
    config = load_config(PHASE5_CONFIG)
    evaluator = CandidateComplianceEvaluator(config["colregs"])
    ownship = _ownship(np.zeros(5))
    straight = _target(np.zeros((2, 5)), np.ones(5))
    turning = _target(
        np.array([[0.0, 0.3, 0.3, 0.3, 0.3], [0.0, 0.3, 0.3, 0.3, 0.3]]),
        np.ones(5),
    )

    straight_probability = evaluator.evaluate(
        ownship,
        straight,
        OwnshipResponsibility.GIVE_WAY,
        EncounterPhase.NORMAL_MANEUVER,
    )
    turning_probability = evaluator.evaluate(
        ownship,
        turning,
        OwnshipResponsibility.GIVE_WAY,
        EncounterPhase.NORMAL_MANEUVER,
    )

    assert straight_probability == 1.0
    assert turning_probability == 0.0
