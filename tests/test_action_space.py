"""Configured 15-action grid and temporal constraints."""

from __future__ import annotations

import copy

import pytest

from acbr_siqn.environment.action_space import (
    CommandConstraintController,
    DiscreteManeuverSpace,
)
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE1_CONFIG


def _components():
    config = load_config(PHASE1_CONFIG)["action_space"]
    space = DiscreteManeuverSpace(config)
    controller = CommandConstraintController(space, config)
    return config, space, controller


def test_action_grid_contains_configured_three_by_five_commands() -> None:
    config, space, _ = _components()
    assert space.n == 15
    assert space.neutral_index == 7
    assert space.decode(0).longitudinal_name == "decelerate"
    assert space.decode(0).yaw_name == "hard_port"
    assert space.decode(14).longitudinal_name == "accelerate"
    assert space.decode(14).yaw_name == "hard_starboard"
    assert {item.longitudinal_command for item in space.actions} == set(
        config["longitudinal_commands"].values()
    )
    assert {item.yaw_rate_command for item in space.actions} == set(
        config["yaw_rate_commands"].values()
    )


def test_hold_hysteresis_rate_limits_and_emergency_interruption() -> None:
    config, space, controller = _components()
    pending = controller.decide(0)
    assert pending.selected_index == space.neutral_index
    assert pending.held is True

    switched = controller.decide(0)
    assert switched.selected_index == 0
    assert switched.switched is True
    assert abs(switched.applied_longitudinal_command) <= config[
        "max_longitudinal_command_delta"
    ]
    assert abs(switched.applied_yaw_rate_command) <= config[
        "max_yaw_rate_command_delta"
    ]

    held = controller.decide(14)
    assert held.selected_index == 0
    assert held.held is True

    emergency = controller.decide(14, emergency=True)
    assert emergency.selected_index == 14
    assert emergency.emergency_interruption is True
    assert emergency.switched is True
    assert abs(
        emergency.applied_longitudinal_command
        - emergency.previous_longitudinal_command
    ) <= config["max_longitudinal_command_delta"] + 1e-12
    assert abs(
        emergency.applied_yaw_rate_command - emergency.previous_yaw_rate_command
    ) <= config["max_yaw_rate_command_delta"] + 1e-12


def test_invalid_action_fails_fast() -> None:
    _, space, _ = _components()
    with pytest.raises(IndexError):
        space.decode(15)
    with pytest.raises(TypeError):
        space.decode(1.5)


def test_opposite_yaw_confirmation_filters_only_direction_reversal() -> None:
    config, space, _ = _components()
    intervention = copy.deepcopy(config)
    intervention["minimum_action_hold_steps"] = 1
    intervention["switch_hysteresis_steps"] = 1
    intervention["opposite_yaw_confirmation_steps"] = 2
    controller = CommandConstraintController(space, intervention)

    port = controller.decide(0)
    assert port.selected_index == 0

    first_starboard = controller.decide(4)
    assert first_starboard.selected_index == 0
    assert first_starboard.held is True

    confirmed_starboard = controller.decide(9)
    assert confirmed_starboard.selected_index == 9
    assert confirmed_starboard.switched is True

    controller.reset()
    controller.decide(0)
    same_sign_speed_change = controller.decide(5)
    assert same_sign_speed_change.selected_index == 5
    assert same_sign_speed_change.switched is True

    emergency_reversal = controller.decide(14, emergency=True)
    assert emergency_reversal.selected_index == 14
    assert emergency_reversal.emergency_interruption is True
