"""Shared scene encoder and scalar task Dueling Double-DQN tests."""

from __future__ import annotations

import torch

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.policy.target_set_encoder import TargetSetEncoder
from acbr_siqn.policy.task_dueling_dqn import double_dqn_next_values
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE2_CONFIG


def test_target_encoder_is_masked_and_permutation_invariant() -> None:
    torch.manual_seed(4)
    encoder = TargetSetEncoder(8, 16, 12)
    targets = torch.randn(2, 4, 8)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    original = encoder(targets, mask)

    permutation = torch.tensor([2, 0, 1, 3])
    permuted = encoder(targets[:, permutation], mask[:, permutation])
    assert torch.allclose(original, permuted, atol=1e-6)

    padded_changed = targets.clone()
    padded_changed[~mask] = 1.0e6
    assert torch.allclose(original, encoder(padded_changed, mask), atol=1e-6)


def test_shared_encoder_and_task_head_return_scalar_q_per_action() -> None:
    config = load_config(PHASE2_CONFIG)
    env = ACBREnv(config, seed=23)
    observation, _ = env.reset(seed=23)
    tensorizer = SceneTensorizer(config["observation"])
    inputs = tensorizer.batch([observation, observation])
    policy = build_phase2_policy(config, tensorizer)
    embedding = policy.encode(inputs)
    q_values = policy.task_values(inputs)
    assert embedding.shape == (
        2,
        config["task_network"]["shared_encoder"]["scene_embedding_dimension"],
    )
    assert q_values.shape == (2, 15)
    assert torch.isfinite(q_values).all()


def test_double_dqn_selects_online_and_evaluates_target() -> None:
    online = torch.tensor([[1.0, 5.0, 2.0], [9.0, 1.0, 2.0]])
    target = torch.tensor([[100.0, 7.0, 8.0], [3.0, 40.0, 50.0]])
    values = double_dqn_next_values(online, target)
    assert torch.equal(values, torch.tensor([[7.0], [3.0]]))
