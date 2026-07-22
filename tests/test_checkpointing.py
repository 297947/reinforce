"""Phase 2 checkpoint contract and roundtrip tests."""

from __future__ import annotations

import torch
import pytest

from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.training.checkpointing import (
    CHECKPOINT_FORMAT_VERSION,
    CheckpointVersionError,
    load_checkpoint,
    save_checkpoint,
)
from acbr_siqn.training.replay_buffer import REPLAY_BUFFER_VERSION
from acbr_siqn.training.trainer import Phase2Trainer
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE2_CONFIG


def test_checkpoint_roundtrip_includes_required_metadata(tmp_path) -> None:
    config = load_config(PHASE2_CONFIG)
    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    trainer = Phase2Trainer(config, policy, tensorizer)
    expected = {
        name: value.detach().clone() for name, value in policy.state_dict().items()
    }
    path = tmp_path / "phase2.pt"
    save_checkpoint(
        path,
        trainer.policy,
        trainer.target_policy,
        trainer.optimizer,
        resolved_config=config,
        random_seed=config["training"]["seed"],
        training_step=7,
        normalization_statistics={"type": "identity"},
        git_commit_hash="test-commit",
    )
    with torch.no_grad():
        for parameter in trainer.policy.parameters():
            parameter.add_(1.0)
    metadata = load_checkpoint(
        path,
        trainer.policy,
        trainer.target_policy,
        trainer.optimizer,
    )
    for name, value in trainer.policy.state_dict().items():
        assert torch.equal(value, expected[name])
    assert metadata["training_step"] == 7
    assert metadata["random_seed"] == config["training"]["seed"]
    assert metadata["git_commit_hash"] == "test-commit"
    assert metadata["replay_buffer_version"] == REPLAY_BUFFER_VERSION
    assert metadata["resolved_config"] == config


def test_incompatible_checkpoint_version_is_rejected(tmp_path) -> None:
    config = load_config(PHASE2_CONFIG)
    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    trainer = Phase2Trainer(config, policy, tensorizer)
    path = tmp_path / "phase2.pt"
    save_checkpoint(
        path,
        trainer.policy,
        trainer.target_policy,
        trainer.optimizer,
        resolved_config=config,
        random_seed=23,
        training_step=0,
        git_commit_hash="test-commit",
    )
    payload = torch.load(path)
    payload["checkpoint_format_version"] = CHECKPOINT_FORMAT_VERSION + 1
    torch.save(payload, path)
    with pytest.raises(CheckpointVersionError):
        load_checkpoint(path, trainer.policy, trainer.target_policy)
