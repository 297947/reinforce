"""Run the explicit-label transition dataset/trainer chain once on CPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.training.residual_trainer import (
    ActionConditionedResidualTrainer,
    load_residual_model_artifact,
)
from acbr_siqn.training.transition_dataset import (
    ModeTransitionDataset,
    ModeTransitionDatasetCollector,
)
from acbr_siqn.utils.config import load_config


def run(config_path: Path) -> dict[str, object]:
    config = load_config(config_path)
    data_config = config["training"]["action_conditioned_data"]
    collector = ModeTransitionDatasetCollector(config, device="cpu")
    dataset = collector.collect(
        data_config["smoke_scenarios"],
        data_config["smoke_seeds"],
        int(data_config["smoke_episodes_per_scenario"]),
    )
    with TemporaryDirectory(prefix="acbr_phase7_transition_") as directory:
        dataset_path = Path(directory) / "transitions.pkl"
        artifact_path = Path(directory) / "residual.pt"
        checkpoint_path = Path(directory) / "phase7_with_residual.pt"
        dataset.save(dataset_path)
        restored = ModeTransitionDataset.load(dataset_path)
        trainer = ActionConditionedResidualTrainer(config, device="cpu")
        result = trainer.train_dataset(
            restored, int(data_config["smoke_updates"])
        )
        artifact_id = trainer.save(artifact_path, restored)
        verifier = ActionConditionedResidualTrainer(config, device="cpu")
        metadata = verifier.load(artifact_path)
        main_runner = Phase7TrainingRunner(config, device="cpu")
        injected = load_residual_model_artifact(
            artifact_path,
            main_runner.action_conditioned_model,
            config,
        )
        main_training = main_runner.smoke()
        main_checkpoint_id = main_runner.save(checkpoint_path)
        resumed_runner = Phase7TrainingRunner(config, device="cpu")
        resumed_metadata = resumed_runner.load(checkpoint_path)
        residual_preserved = all(
            torch.equal(left, right)
            for left, right in zip(
                main_runner.action_conditioned_model.parameters(),
                resumed_runner.action_conditioned_model.parameters(),
            )
        )
    losses = (
        result.total_loss,
        result.negative_log_likelihood,
        result.kl_to_base,
        result.residual_l2,
    )
    if not np.isfinite(losses).all():
        raise FloatingPointError("transition residual smoke losses are invalid")
    return {
        "mode": config["mode"],
        "device": "cpu",
        "dataset_version": restored.version,
        "record_count": len(restored.records),
        "explicit_simulator_labels": True,
        "train_partition_only": True,
        "behavior_family_not_a_model_feature": True,
        "optimizer_step_completed": result.optimizer_steps == 1,
        "artifact_roundtrip": metadata["artifact_id"] == artifact_id,
        "artifact_injected_into_main_runner": injected["artifact_id"] == artifact_id,
        "main_task_safety_update_after_injection": (
            main_training.update_count == 1
        ),
        "injected_residual_checkpoint_resume": (
            resumed_metadata["checkpoint_id"] == main_checkpoint_id
            and residual_preserved
        ),
        "trained_for_scientific_result": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT
        / "config"
        / "acbr_siqn"
        / "phase7_training_evaluation.json",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
