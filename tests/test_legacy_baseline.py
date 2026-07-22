"""Phase 0 preservation tests for the original research baseline."""

from __future__ import annotations

import json
import random

import numpy as np
import torch

from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.seeding import seed_everything
from marinenav_env.envs.marinenav_env import MarineNavEnv2
from policy.DQN_model import DQN_Policy
from policy.IQN_model import IQN_Policy
from tests.conftest import LEGACY_CONFIG, REPOSITORY_ROOT


def test_original_configuration_loads() -> None:
    wrapper = load_config(LEGACY_CONFIG)
    with (REPOSITORY_ROOT / wrapper["training_config"]).open(
        "r", encoding="utf-8"
    ) as stream:
        config = json.load(stream)
    assert config["use_iqn"] is True
    assert config["training_schedule"]["timesteps"][0] == 0


def test_original_environment_runs_short_rollout() -> None:
    env = MarineNavEnv2(seed=7)
    states, _, _ = env.reset()
    assert len(states) == len(env.robots) == 6
    assert all(len(state) == 39 for state in states)
    assert env.robots[0].compute_actions_dimension() == 9
    for _ in range(5):
        actions = [4 if not robot.deactivated else None for robot in env.robots]
        states, rewards, dones, infos = env.step(actions)
    assert env.episode_timesteps == 5
    assert np.isfinite(np.asarray(rewards)).all()
    assert len(dones) == len(infos) == 6


def test_original_dqn_and_iqn_forward_with_supplied_checkpoints() -> None:
    wrapper = load_config(LEGACY_CONFIG)
    state = torch.zeros((2, 39), dtype=torch.float32)
    dqn = DQN_Policy.load(str(REPOSITORY_ROOT / wrapper["dqn_checkpoint"]), "cpu")
    iqn = IQN_Policy.load(str(REPOSITORY_ROOT / wrapper["iqn_checkpoint"]), "cpu")
    with torch.no_grad():
        q_values = dqn(state)
        quantiles, taus = iqn(state)
    assert q_values.shape == (2, 9)
    assert quantiles.shape == (2, 8, 9)
    assert taus.shape == (2, 8, 1)
    assert torch.isfinite(q_values).all()
    assert torch.isfinite(quantiles).all()


def test_legacy_iqn_samples_lower_return_tail() -> None:
    model = IQN_Policy(4, 15, 20, 32, 120, 160, 156, 9, device="cpu")
    _, taus = model.calc_cos(batch_size=64, num_tau=32, cvar=0.2)
    assert float(taus.min()) >= 0.0
    assert float(taus.max()) <= 0.2


def test_unified_seed_utility_is_reproducible() -> None:
    first_rng = seed_everything(123)
    first = (random.random(), float(np.random.random()), float(first_rng.random()))
    second_rng = seed_everything(123)
    second = (random.random(), float(np.random.random()), float(second_rng.random()))
    assert first == second
