"""Open-set posterior, duration, UNKNOWN, and switch-probability tests."""

from __future__ import annotations

import numpy as np
import pytest

from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverMode
from acbr_siqn.belief.open_set_filter import OpenSetManeuverFilter
from acbr_siqn.utils.config import load_config
from tests.belief_helpers import (
    advance_constant_turn,
    advance_constant_velocity,
    observed_state,
)
from tests.conftest import PHASE3_CONFIG


def _filter(target_id: str = "synthetic") -> OpenSetManeuverFilter:
    config = load_config(PHASE3_CONFIG)
    return OpenSetManeuverFilter(
        target_id,
        config["belief"],
        decision_dt=0.5,
        nominal_acceleration=0.3,
        nominal_turn_rate=0.35,
    )


@pytest.mark.parametrize(
    "expected_mode",
    [
        ManeuverMode.CV,
        ManeuverMode.CA_POSITIVE,
        ManeuverMode.CA_NEGATIVE,
        ManeuverMode.CT_LEFT,
        ManeuverMode.CT_RIGHT,
    ],
)
def test_each_nominal_motion_sequence_selects_its_gaussian_mode(
    expected_mode: ManeuverMode,
) -> None:
    mode_filter = _filter(expected_mode.value)
    position = np.array([0.0, 0.0])
    velocity = np.array(
        [1.5 if expected_mode is ManeuverMode.CA_NEGATIVE else 1.0, 0.0]
    )
    heading = 0.0
    belief = mode_filter.update(observed_state(position, velocity, heading))
    for _ in range(10):
        if expected_mode is ManeuverMode.CV:
            position, velocity = advance_constant_velocity(position, velocity, 0.5)
        elif expected_mode in {
            ManeuverMode.CA_POSITIVE,
            ManeuverMode.CA_NEGATIVE,
        }:
            acceleration = (
                0.3 if expected_mode is ManeuverMode.CA_POSITIVE else -0.3
            )
            old_velocity = velocity.copy()
            velocity = velocity + np.array([acceleration * 0.5, 0.0])
            position = position + 0.25 * (old_velocity + velocity)
        else:
            yaw_rate = 0.35 if expected_mode is ManeuverMode.CT_LEFT else -0.35
            position, velocity, heading = advance_constant_turn(
                position, velocity, heading, yaw_rate=yaw_rate, dt=0.5
            )
        belief = mode_filter.update(observed_state(position, velocity, heading))
    assert belief.dominant_mode is expected_mode


def test_mode_posterior_is_normalized_and_covariance_is_psd() -> None:
    mode_filter = _filter()
    position = np.array([0.0, 0.0])
    velocity = np.array([1.0, 0.0])
    beliefs = [mode_filter.update(observed_state(position, velocity, 0.0))]
    for _ in range(8):
        position, velocity = advance_constant_velocity(position, velocity, 0.5)
        beliefs.append(mode_filter.update(observed_state(position, velocity, 0.0)))
    for belief in beliefs:
        probabilities = np.array(
            [belief.mode_probabilities[mode] for mode in ALL_MODES]
        )
        covariance = np.asarray(belief.state_covariance)
        assert np.all(probabilities >= 0.0)
        assert np.isclose(probabilities.sum(), 1.0)
        assert np.isfinite(belief.unknown_probability)
        assert np.isfinite(belief.mode_entropy)
        assert np.allclose(covariance, covariance.T, atol=1e-9)
        assert np.linalg.eigvalsh(covariance).min() >= -1e-10
    assert beliefs[-1].dominant_mode is ManeuverMode.CV
    assert beliefs[-1].mode_duration > 1


def test_switch_probability_rises_after_genuine_scripted_turn_change() -> None:
    mode_filter = _filter("switch")
    position = np.array([0.0, 0.0])
    velocity = np.array([1.0, 0.0])
    heading = 0.0
    belief = mode_filter.update(observed_state(position, velocity, heading))
    for _ in range(10):
        position, velocity = advance_constant_velocity(position, velocity, 0.5)
        belief = mode_filter.update(observed_state(position, velocity, heading))
    steady_switch_probability = belief.switch_probability

    post_change = []
    for _ in range(3):
        position, velocity, heading = advance_constant_turn(
            position, velocity, heading, yaw_rate=-0.35, dt=0.5
        )
        post_change.append(
            mode_filter.update(observed_state(position, velocity, heading))
        )
    assert max(item.switch_probability for item in post_change) > (
        steady_switch_probability + 0.05
    )
    assert post_change[-1].dominant_mode is ManeuverMode.CT_RIGHT


def test_one_small_outlier_does_not_force_a_mode_switch() -> None:
    mode_filter = _filter("outlier")
    position = np.array([0.0, 0.0])
    velocity = np.array([1.0, 0.0])
    mode_filter.update(observed_state(position, velocity, 0.0))
    for _ in range(8):
        position, velocity = advance_constant_velocity(position, velocity, 0.5)
        mode_filter.update(observed_state(position, velocity, 0.0))
    position = position + np.array([0.5, 0.08])
    outlier_velocity = velocity + np.array([0.0, 0.03])
    belief = mode_filter.update(
        observed_state(position, outlier_velocity, heading=0.0)
    )
    assert belief.dominant_mode is ManeuverMode.CV
    assert belief.switch_probability < 0.5


def test_large_non_nominal_innovation_activates_unknown_mode() -> None:
    mode_filter = _filter("unknown")
    position = np.array([0.0, 0.0])
    velocity = np.array([1.0, 0.0])
    mode_filter.update(observed_state(position, velocity, 0.0))
    for _ in range(7):
        position, velocity = advance_constant_velocity(position, velocity, 0.5)
        mode_filter.update(observed_state(position, velocity, 0.0))
    belief = mode_filter.update(
        observed_state(
            position=np.array([8.0, 0.0]),
            velocity=np.array([4.0, 2.0]),
            heading=0.0,
        )
    )
    assert belief.dominant_mode is ManeuverMode.UNKNOWN
    assert belief.unknown_probability > 0.9
    assert belief.switch_probability > 0.5
