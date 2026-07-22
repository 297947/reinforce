"""Belief-conditioned target sampling and common-random-number tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.risk.target_sampler import TargetTrajectorySampler
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE4_CONFIG


def test_explicit_common_random_numbers_reproduce_target_trajectories() -> None:
    config = load_config(PHASE4_CONFIG)
    env = ACBREnv(config, seed=43)
    observation, _ = env.reset(seed=43)
    sampler = TargetTrajectorySampler(config)
    random_numbers = sampler.generate_common_random_numbers(
        len(observation.targets), np.random.default_rng(14)
    )
    first, _ = sampler.sample_all(
        observation, np.random.default_rng(1), random_numbers=random_numbers
    )
    second, _ = sampler.sample_all(
        observation, np.random.default_rng(999), random_numbers=random_numbers
    )
    assert set(first) == set(second)
    for target_id in first:
        assert np.array_equal(first[target_id].mode_indices, second[target_id].mode_indices)
        assert np.array_equal(first[target_id].positions, second[target_id].positions)
        assert first[target_id].positions.shape == (32, 12, 2)
        assert np.isfinite(first[target_id].positions).all()
