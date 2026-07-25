"""Reproducible bounded Phase 7 training and scenario-suite evaluation CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.evaluation.evaluator import ScenarioEvaluator
from acbr_siqn.training.checkpointing import load_checkpoint
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.training.residual_trainer import load_residual_model_artifact
from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.progress import TerminalProgress


def train(arguments: argparse.Namespace) -> dict[str, object]:
    config = load_config(arguments.config)
    runner = Phase7TrainingRunner(config, device=arguments.device)
    initial_environment_steps = 0
    if arguments.resume:
        metadata = runner.load(arguments.checkpoint)
        initial_environment_steps = runner.environment_steps
        if metadata["checkpoint_id"] is None:
            raise RuntimeError("resume checkpoint has no content identifier")
    residual_artifact_id = None
    if arguments.residual_artifact is not None:
        residual_metadata = load_residual_model_artifact(
            arguments.residual_artifact,
            runner.action_conditioned_model,
            config,
            map_location=arguments.device,
        )
        residual_artifact_id = residual_metadata["artifact_id"]
    runner.collect_steps(arguments.collection_steps, arguments.epsilon)
    runner.train_updates(arguments.updates)
    checkpoint_id = runner.save(arguments.checkpoint)
    return {
        "operation": "train",
        "config": str(arguments.config),
        "seed": int(config["training"]["seed"]),
        "resumed": bool(arguments.resume),
        "initial_environment_steps": initial_environment_steps,
        "loaded_residual_artifact_id": residual_artifact_id,
        "environment_steps": runner.environment_steps,
        "updates": int(arguments.updates),
        "checkpoint": str(arguments.checkpoint),
        "checkpoint_id": checkpoint_id,
        "scientific_evaluation": False,
    }


def evaluate(arguments: argparse.Namespace, oracle: bool) -> dict[str, object]:
    config = load_config(arguments.config)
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
    evaluator = ScenarioEvaluator(
        config,
        runner.trainer.policy,
        runner.tensorizer,
        checkpoint_id=metadata["checkpoint_id"],
        action_conditioned_model=runner.action_conditioned_model,
        device=arguments.device,
    )
    definitions = evaluator.suite.select(
        scenario_ids=arguments.scenarios or None,
        partition=arguments.partition,
    )
    seeds = (
        [int(item) for item in arguments.seeds]
        if arguments.seeds
        else [int(item) for item in config["evaluation"]["seeds"]]
    )
    total_episodes = len(definitions) * len(seeds)
    progress = TerminalProgress(max(1, total_episodes), "Phase 7 evaluation")
    progress.update(0, force=True)
    try:
        report = evaluator.evaluate(
            definitions,
            seeds,
            oracle=oracle,
            progress_callback=lambda current, total: progress.update(current),
        )
    finally:
        progress.close(total_episodes)
    report.save_json(arguments.report)
    return {
        "operation": "oracle-evaluate" if oracle else "evaluate",
        "config": str(arguments.config),
        "seeds": seeds,
        "episode_count": report.episode_count,
        "checkpoint_id": report.checkpoint_id,
        "report": str(arguments.report),
        "oracle": oracle,
        "metric_values_written_to_report": True,
    }


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument(
        "operation", choices=("train", "evaluate", "oracle-evaluate")
    )
    root.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "acbr_siqn" / "phase7_training_evaluation.json",
    )
    root.add_argument("--checkpoint", type=Path, required=True)
    root.add_argument("--device", default="cpu")
    root.add_argument(
        "--residual-artifact",
        type=Path,
        help="explicit-label residual artifact to apply before collection",
    )
    root.add_argument(
        "--resume",
        action="store_true",
        help="resume exact Phase 7 replay/curriculum/RNG state from --checkpoint",
    )
    root.add_argument("--collection-steps", type=int, default=4)
    root.add_argument("--updates", type=int, default=1)
    root.add_argument("--epsilon", type=float, default=0.1)
    root.add_argument("--report", type=Path, default=Path("logs/phase7_evaluation.json"))
    root.add_argument("--scenarios", nargs="*")
    root.add_argument("--partition", choices=("train", "validation", "test_unseen"))
    root.add_argument("--seeds", nargs="*", type=int)
    return root


def main() -> None:
    arguments = parser().parse_args()
    if arguments.operation == "train":
        result = train(arguments)
    else:
        result = evaluate(
            arguments, oracle=arguments.operation == "oracle-evaluate"
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
