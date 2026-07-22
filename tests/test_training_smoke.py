"""End-to-end Phase 2 CPU collection, replay, and optimizer smoke test."""

from __future__ import annotations

import numpy as np
import torch

from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.training.replay_buffer import ReplayBuffer
from acbr_siqn.training.trainer import Phase2Trainer
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE2_CONFIG
from tests.helpers import collect_transitions


def _changed(before: dict[str, torch.Tensor], module) -> bool:
    return any(
        not torch.equal(before[name], value)
        for name, value in module.state_dict().items()
    )


def test_environment_collection_replay_and_both_updates_run_on_cpu() -> None:
    config = load_config(PHASE2_CONFIG)
    batch_size = int(config["training"]["batch_size"])
    _, transitions = collect_transitions(
        config, int(config["training"]["smoke_collection_steps"])
    )
    replay = ReplayBuffer(
        capacity=int(config["training"]["replay_capacity"]),
        batch_size=batch_size,
        seed=int(config["training"]["seed"]),
    )
    for transition in transitions:
        replay.add(transition)

    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    trainer = Phase2Trainer(config, policy, tensorizer, device="cpu")
    task_before = {
        name: value.detach().clone()
        for name, value in trainer.policy.task_head.state_dict().items()
    }
    safety_before = {
        name: value.detach().clone()
        for name, value in trainer.policy.safety_head.state_dict().items()
    }
    losses = trainer.update_from_replay(replay)
    assert np.isfinite(losses.task_loss)
    assert np.isfinite(losses.safety_loss)
    assert _changed(task_before, trainer.policy.task_head)
    assert _changed(safety_before, trainer.policy.safety_head)
    assert trainer.training_step == 2
    assert all(
        torch.isfinite(parameter).all() for parameter in trainer.policy.parameters()
    )
    assert all(
        torch.isfinite(parameter).all()
        for parameter in trainer.target_policy.parameters()
    )
