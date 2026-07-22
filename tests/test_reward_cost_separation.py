"""Navigation, actual safety cost, and COLREGs score remain separate."""

from __future__ import annotations

from dataclasses import fields

import pytest

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.environment.contracts import (
    NavigationRewardBreakdown,
    SafetyCostBreakdown,
)
from tests.conftest import PHASE1_CONFIG


def test_component_contracts_are_disjoint_and_sum_to_public_signals() -> None:
    env = ACBREnv.from_config_file(PHASE1_CONFIG, seed=17)
    env.reset(seed=17)
    result = env.step(env.action_space.neutral_index)
    navigation_names = {field.name for field in fields(NavigationRewardBreakdown)}
    safety_names = {field.name for field in fields(SafetyCostBreakdown)}
    assert navigation_names == {
        "goal_progress",
        "goal_completion",
        "time_cost",
        "energy_cost",
        "action_smoothness",
    }
    assert safety_names == {"collision", "ship_domain_intrusion", "dangerous_cpa"}
    assert navigation_names.isdisjoint(safety_names)
    assert "colregs_violation_score" not in navigation_names | safety_names
    assert result.navigation_reward == pytest.approx(result.info.navigation.total)
    assert result.actual_safety_cost == pytest.approx(result.info.safety.total)


def test_collision_increases_only_actual_safety_cost() -> None:
    env = ACBREnv.from_config_file(PHASE1_CONFIG, seed=17)
    env.reset(seed=17)
    target = env.targets[0]
    target.x = env.ownship.x
    target.y = env.ownship.y
    target.speed = 0.0
    for other in env.targets[1:]:
        other.x = env.width
        other.y = env.height
    result = env.step(env.action_space.neutral_index, emergency_redecision=True)
    assert result.terminated is True
    assert result.info.termination_reason == "collision"
    assert result.info.safety.collision == pytest.approx(
        env.config["safety_cost"]["collision"]
    )
    assert result.actual_safety_cost >= result.info.safety.collision
    assert result.info.navigation.goal_completion == 0.0
