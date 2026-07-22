"""Phase 3 environment belief integration without behavior-label leakage."""

from __future__ import annotations

import numpy as np

from acbr_siqn.belief.mode_definitions import ALL_MODES
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE2_CONFIG, PHASE3_CONFIG


def test_phase3_environment_exposes_finite_beliefs_without_generator_labels() -> None:
    config = load_config(PHASE3_CONFIG)
    env = ACBREnv(config, seed=31)
    observation, _ = env.reset(seed=31)
    assert len(observation.belief_summaries) == len(observation.targets)
    for _ in range(12):
        result = env.step(7)
        observation = result.observation
        for belief in observation.belief_summaries:
            assert set(belief.mode_probabilities) == set(ALL_MODES)
            assert np.isclose(sum(belief.mode_probabilities.values()), 1.0)
            assert np.isfinite(belief.feature_vector()).all()
            assert "SUDDEN_SWITCH" not in belief.mode_probabilities
            assert "UNSEEN_TEST_BEHAVIOR" not in belief.mode_probabilities
        if result.terminated or result.truncated:
            break


def test_phase2_observation_keeps_belief_interface_disabled() -> None:
    config = load_config(PHASE2_CONFIG)
    env = ACBREnv(config, seed=23)
    observation, _ = env.reset(seed=23)
    assert observation.belief_summaries == ()
