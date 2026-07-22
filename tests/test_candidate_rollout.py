"""All-action lightweight ownship candidate rollout tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.risk.candidate_rollout import CandidateOwnshipRollout
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE4_CONFIG


def test_all_fifteen_candidate_actions_have_finite_distinct_rollouts() -> None:
    config = load_config(PHASE4_CONFIG)
    env = ACBREnv(config, seed=43)
    observation, _ = env.reset(seed=43)
    rollout = CandidateOwnshipRollout(config)
    trajectories = rollout.rollout_all(observation)
    assert len(trajectories) == 15
    assert [item.action_index for item in trajectories] == list(range(15))
    for trajectory in trajectories:
        assert trajectory.positions.shape == (12, 2)
        assert trajectory.velocities.shape == (12, 2)
        assert np.isfinite(trajectory.positions).all()
    endpoints = np.stack([trajectory.positions[-1] for trajectory in trajectories])
    assert np.unique(np.round(endpoints, decimals=6), axis=0).shape[0] > 1
