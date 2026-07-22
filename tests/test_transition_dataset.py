"""Explicit simulator-label dataset and bounded residual optimizer tests."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from acbr_siqn.training.residual_trainer import (
    ActionConditionedResidualTrainer,
    load_residual_model_artifact,
)
from acbr_siqn.training.transition_dataset import (
    MODE_TRANSITION_DATASET_VERSION,
    ModeTransitionDataset,
    ModeTransitionDatasetCollector,
    ModeTransitionDatasetVersionError,
)
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE7_CONFIG


def test_explicit_transition_dataset_roundtrip_and_cpu_update(tmp_path) -> None:
    config = load_config(PHASE7_CONFIG)
    collector = ModeTransitionDatasetCollector(config, device="cpu")
    dataset = collector.collect(["head_on"], [71])
    assert len(dataset.records) == 4
    assert dataset.version == MODE_TRANSITION_DATASET_VERSION
    assert {record.partition for record in dataset.records} == {"train"}
    assert all(record.source_duration >= 1 for record in dataset.records)
    assert all(
        not hasattr(record.candidate_features, "behavior_family")
        for record in dataset.records
    )
    assert all(
        record.requested_action_id == record.requested_action_index
        and record.resolved_action_id == record.action_index
        and record.executed_speed_command == record.applied_longitudinal_command
        and record.executed_yaw_rate_command == record.applied_yaw_rate_command
        and record.candidate_features.resolved_action_id == record.resolved_action_id
        for record in dataset.records
    )
    bad_features = replace(
        dataset.records[0].candidate_features,
        resolved_action_id=(dataset.records[0].resolved_action_id + 1) % 15,
    )
    with pytest.raises(ValueError, match="feature action"):
        replace(dataset.records[0], candidate_features=bad_features)
    assert any(
        record.requested_action_index != record.action_index
        for record in dataset.records
    )
    assert all(
        record.candidate_features.ownship_speed_command
        == pytest.approx(record.applied_longitudinal_command)
        and record.candidate_features.ownship_yaw_rate_command
        == pytest.approx(record.applied_yaw_rate_command)
        for record in dataset.records
    )
    repeated = ModeTransitionDatasetCollector(config, device="cpu").collect(
        ["head_on"], [71]
    )
    assert repeated.records == dataset.records

    path = tmp_path / "mode_transitions.pkl"
    dataset.save(path)
    restored = ModeTransitionDataset.load(path)
    assert restored.records == dataset.records
    assert restored.scenario_ids == ("head_on",)

    trainer = ActionConditionedResidualTrainer(config, device="cpu")
    before = [parameter.detach().clone() for parameter in trainer.model.parameters()]
    result = trainer.train_dataset(restored, updates=1)
    assert result.optimizer_steps == 1
    assert trainer.model.has_supervised_updates is True
    assert np.isfinite(
        [
            result.total_loss,
            result.negative_log_likelihood,
            result.kl_to_base,
            result.residual_l2,
        ]
    ).all()
    assert any(
        not torch.equal(left, right)
        for left, right in zip(before, trainer.model.parameters())
    )

    artifact = tmp_path / "residual.pt"
    artifact_id = trainer.save(artifact, restored)
    reloaded_trainer = ActionConditionedResidualTrainer(config, device="cpu")
    metadata = reloaded_trainer.load(artifact)
    assert metadata["artifact_id"] == artifact_id
    assert metadata["optimizer_steps"] == 1
    injected_trainer = ActionConditionedResidualTrainer(config, device="cpu")
    injected = load_residual_model_artifact(
        artifact, injected_trainer.model, config
    )
    assert injected["artifact_id"] == artifact_id
    assert injected_trainer.model.has_supervised_updates is True
    for expected, actual in zip(
        trainer.model.parameters(), injected_trainer.model.parameters()
    ):
        assert torch.equal(expected, actual)

    incompatible_config = copy.deepcopy(restored.resolved_config)
    incompatible_config["prediction"]["horizon_steps"] += 1
    incompatible = ModeTransitionDataset(
        records=restored.records,
        resolved_config=incompatible_config,
        seeds=restored.seeds,
        scenario_ids=restored.scenario_ids,
    )
    with pytest.raises(ValueError, match="prediction contract"):
        trainer.train_dataset(incompatible, updates=1)


def test_transition_collection_rejects_non_train_scenario() -> None:
    config = load_config(PHASE7_CONFIG)
    collector = ModeTransitionDatasetCollector(config, device="cpu")
    with pytest.raises(ValueError, match="train-partition"):
        collector.collect(["non_compliance"], [71])


def test_transition_dataset_version_mismatch_is_clear() -> None:
    with pytest.raises(ModeTransitionDatasetVersionError, match="version"):
        ModeTransitionDataset.from_state_dict(
            {
                "dataset_type": "action_conditioned_mode_transition",
                "version": MODE_TRANSITION_DATASET_VERSION + 1,
            }
        )
