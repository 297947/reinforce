"""Collect explicit interaction labels or train the bounded transition residual."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.training.checkpointing import load_checkpoint
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.training.residual_trainer import ActionConditionedResidualTrainer
from acbr_siqn.training.transition_dataset import (
    ModeTransitionDataset,
    ModeTransitionDatasetCollector,
)
from acbr_siqn.utils.config import load_config


def collect(arguments: argparse.Namespace) -> dict[str, object]:
    config = load_config(arguments.config)
    data_config = config["training"]["action_conditioned_data"]
    policy = None
    residual = None
    policy_checkpoint_id = None
    if arguments.checkpoint is not None:
        runner = Phase7TrainingRunner(config, device=arguments.device)
        metadata = load_checkpoint(
            arguments.checkpoint,
            runner.trainer.policy,
            runner.trainer.target_policy,
            runner.trainer.optimizer,
            auxiliary_models={
                "action_conditioned_transition": runner.action_conditioned_model
            },
        )
        if metadata["resolved_config"] != config:
            raise ValueError(
                "transition collection checkpoint must use the exact resolved config"
            )
        policy = runner.trainer.policy
        residual = runner.action_conditioned_model
        policy_checkpoint_id = metadata["checkpoint_id"]
    collector = ModeTransitionDatasetCollector(
        config,
        policy=policy,
        action_conditioned_model=residual,
        device=arguments.device,
    )
    scenarios = arguments.scenarios or data_config["smoke_scenarios"]
    seeds = arguments.seeds or data_config["smoke_seeds"]
    episodes = (
        int(arguments.episodes_per_scenario)
        if arguments.episodes_per_scenario is not None
        else int(data_config["smoke_episodes_per_scenario"])
    )
    dataset = collector.collect(scenarios, seeds, episodes)
    dataset.save(arguments.dataset)
    return {
        "operation": "collect",
        "config": str(arguments.config),
        "dataset": str(arguments.dataset),
        "dataset_version": dataset.version,
        "label_source": dataset.label_source,
        "record_count": len(dataset.records),
        "scenario_ids": list(dataset.scenario_ids),
        "seeds": list(dataset.seeds),
        "policy_checkpoint_id": policy_checkpoint_id,
        "scientific_evaluation": False,
    }


def train(arguments: argparse.Namespace) -> dict[str, object]:
    if arguments.artifact is None:
        raise ValueError("train operation requires --artifact")
    config = load_config(arguments.config)
    dataset = ModeTransitionDataset.load(arguments.dataset)
    trainer = ActionConditionedResidualTrainer(
        config, device=arguments.device
    )
    updates = (
        int(arguments.updates)
        if arguments.updates is not None
        else int(config["training"]["action_conditioned_data"]["smoke_updates"])
    )
    result = trainer.train_dataset(dataset, updates)
    artifact_id = trainer.save(arguments.artifact, dataset)
    return {
        "operation": "train",
        "config": str(arguments.config),
        "dataset": str(arguments.dataset),
        "artifact": str(arguments.artifact),
        "artifact_id": artifact_id,
        "optimizer_steps": result.optimizer_steps,
        "finite_loss": True,
        "scientific_evaluation": False,
    }


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("operation", choices=("collect", "train"))
    root.add_argument(
        "--config",
        type=Path,
        default=ROOT
        / "config"
        / "acbr_siqn"
        / "phase7_training_evaluation.json",
    )
    root.add_argument("--dataset", type=Path, required=True)
    root.add_argument("--artifact", type=Path)
    root.add_argument("--checkpoint", type=Path)
    root.add_argument("--device", default="cpu")
    root.add_argument("--scenarios", nargs="*")
    root.add_argument("--seeds", nargs="*", type=int)
    root.add_argument("--episodes-per-scenario", type=int)
    root.add_argument("--updates", type=int)
    return root


def main() -> None:
    arguments = parser().parse_args()
    result = collect(arguments) if arguments.operation == "collect" else train(arguments)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
