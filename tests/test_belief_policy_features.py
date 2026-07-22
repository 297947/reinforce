"""Belief-to-Q/IQN feature contract and checkpoint compatibility tests."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import pytest
import torch

from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverMode
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.policy.belief_features import BeliefFeatureBuilder
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.training.checkpointing import (
    CheckpointVersionError,
    load_checkpoint,
    save_checkpoint,
)
from acbr_siqn.training.trainer import Phase2Trainer
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE7_CONFIG, PHASE7_NO_BELIEF_CONFIG


def _observation_and_policy():
    config = load_config(PHASE7_CONFIG)
    environment = ACBREnv(config, seed=71)
    observation, _ = environment.reset(seed=71)
    tensorizer = SceneTensorizer(config["observation"])
    torch.manual_seed(71)
    policy = build_phase2_policy(config, tensorizer)
    return config, observation, tensorizer, policy


def test_beliefs_are_id_aligned_and_enter_both_learned_heads() -> None:
    config, observation, tensorizer, policy = _observation_and_policy()
    assert tensorizer.target_feature_dimension == (
        SceneTensorizer.BASE_TARGET_FEATURE_DIMENSION
        + BeliefFeatureBuilder.FEATURE_DIMENSION
    )
    assert policy.architecture_version == 2
    inputs = tensorizer.batch([observation])
    original_q = policy.task_values(inputs)
    taus = torch.linspace(0.1, 0.9, 5).unsqueeze(0)
    original_cost, _ = policy.safety_quantiles(inputs, taus=taus)

    permuted = replace(
        observation,
        targets=tuple(reversed(observation.targets)),
        belief_summaries=observation.belief_summaries,
    )
    permuted_inputs = tensorizer.batch([permuted])
    assert torch.allclose(
        original_q, policy.task_values(permuted_inputs), atol=1.0e-6
    )
    permuted_cost, _ = policy.safety_quantiles(permuted_inputs, taus=taus)
    assert torch.allclose(original_cost, permuted_cost, atol=1.0e-6)

    probabilities = {
        mode: (0.80 if mode is ManeuverMode.CV else 0.04)
        for mode in ALL_MODES
    }
    entropy = -sum(value * math.log(value) for value in probabilities.values())
    changed_belief = replace(
        observation.belief_summaries[0],
        mode_probabilities=probabilities,
        unknown_probability=probabilities[ManeuverMode.UNKNOWN],
        switch_probability=0.75,
        mode_entropy=entropy,
        mode_duration=12,
    )
    changed = replace(
        observation,
        belief_summaries=(changed_belief, *observation.belief_summaries[1:]),
    )
    changed_inputs = tensorizer.batch([changed])
    assert not torch.allclose(inputs.target_features, changed_inputs.target_features)
    assert not torch.allclose(policy.encode(inputs), policy.encode(changed_inputs))
    assert config["observation"]["include_true_behavior"] is False


def test_enabled_belief_features_require_one_summary_per_visible_target() -> None:
    _, observation, tensorizer, _ = _observation_and_policy()
    incomplete = replace(
        observation, belief_summaries=observation.belief_summaries[1:]
    )
    with pytest.raises(ValueError, match="missing maneuver belief"):
        tensorizer.batch([incomplete])


def test_no_belief_ablation_retains_original_eight_target_features() -> None:
    _, observation, _, _ = _observation_and_policy()
    ablation = load_config(PHASE7_NO_BELIEF_CONFIG)
    tensorizer = SceneTensorizer(ablation["observation"])
    policy = build_phase2_policy(ablation, tensorizer)
    assert tensorizer.target_feature_dimension == 8
    assert policy.architecture_version == 1
    assert tensorizer.batch([observation]).target_features.shape[-1] == 8


def test_belief_checkpoint_cannot_load_into_no_belief_architecture(tmp_path) -> None:
    config, _, tensorizer, policy = _observation_and_policy()
    trainer = Phase2Trainer(config, policy, tensorizer)
    checkpoint = tmp_path / "belief_policy.pt"
    save_checkpoint(
        checkpoint,
        trainer.policy,
        trainer.target_policy,
        trainer.optimizer,
        resolved_config=config,
        random_seed=71,
        training_step=0,
        git_commit_hash="test",
    )

    ablation = copy.deepcopy(config)
    ablation["observation"]["learned_belief_features"]["enabled"] = False
    ablation_tensorizer = SceneTensorizer(ablation["observation"])
    ablation_policy = build_phase2_policy(ablation, ablation_tensorizer)
    ablation_trainer = Phase2Trainer(
        ablation, ablation_policy, ablation_tensorizer
    )
    with pytest.raises(CheckpointVersionError, match="architecture"):
        load_checkpoint(
            checkpoint,
            ablation_trainer.policy,
            ablation_trainer.target_policy,
            ablation_trainer.optimizer,
        )
