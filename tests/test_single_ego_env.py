"""Phase 1 controlled-agent and integration invariants."""

from __future__ import annotations

import numpy as np

from acbr_siqn.environment.acbr_env import ACBREnv
from tests.conftest import PHASE1_CONFIG


def test_exactly_one_learned_ownship_and_independent_targets() -> None:
    env = ACBREnv.from_config_file(PHASE1_CONFIG, seed=17)
    assert env.learned_ownship_count == 1
    assert env.ownship.learned_controlled is True
    assert len(env.targets) >= 1
    assert all(target.learned_controlled is False for target in env.targets)
    assert len({id(target.behavior) for target in env.targets}) == len(env.targets)


def test_seeded_reset_is_deterministic() -> None:
    first = ACBREnv.from_config_file(PHASE1_CONFIG, seed=33)
    second = ACBREnv.from_config_file(PHASE1_CONFIG, seed=33)
    first_observation, _ = first.reset(seed=33)
    second_observation, _ = second.reset(seed=33)
    assert first_observation == second_observation


def test_complete_cpu_episode_has_finite_signals() -> None:
    env = ACBREnv.from_config_file(PHASE1_CONFIG, seed=17)
    env.reset(seed=17)
    for step_index in range(env.max_episode_steps):
        result = env.step((step_index + env.action_space.neutral_index) % env.action_size)
        assert np.isfinite(result.navigation_reward)
        assert np.isfinite(result.actual_safety_cost)
        assert np.isfinite(result.info.colregs_violation_score)
        if result.terminated or result.truncated:
            break
    assert result.terminated or result.truncated
    assert env.episode_step <= env.max_episode_steps
