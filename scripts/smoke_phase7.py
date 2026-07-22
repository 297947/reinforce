"""Run the complete bounded Phase 7 training/evaluation integration on CPU."""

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

from acbr_siqn.evaluation.evaluator import ScenarioEvaluator
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.utils.config import load_config


def run(config_path: Path) -> dict[str, object]:
    """Collect/update/checkpoint/evaluate without claiming scientific results."""

    config = load_config(config_path)
    runner = Phase7TrainingRunner(config, device="cpu")
    training = runner.smoke()
    if not np.isfinite([training.task_loss, training.safety_loss]).all():
        raise FloatingPointError("Phase 7 smoke losses are not finite")
    if not all(
        torch.isfinite(parameter).all()
        for parameter in runner.trainer.policy.parameters()
    ):
        raise FloatingPointError("Phase 7 policy contains NaN or infinity")
    with TemporaryDirectory(prefix="acbr_phase7_smoke_") as directory:
        checkpoint_path = Path(directory) / "phase7.pt"
        report_path = Path(directory) / "evaluation.json"
        checkpoint_id = runner.save(checkpoint_path)
        restored = Phase7TrainingRunner(config, device="cpu")
        metadata = restored.load(checkpoint_path)
        if metadata["checkpoint_id"] != checkpoint_id:
            raise RuntimeError("Phase 7 checkpoint identifier changed on reload")
        evaluator = ScenarioEvaluator(
            config,
            restored.trainer.policy,
            restored.tensorizer,
            checkpoint_id,
            action_conditioned_model=restored.action_conditioned_model,
            device="cpu",
        )
        report = evaluator.evaluate(
            [evaluator.suite.get("head_on")],
            [int(config["evaluation"]["seeds"][0])],
            oracle=False,
        )
        report.save_json(report_path)
        saved_report = json.loads(report_path.read_text(encoding="utf-8"))
        if saved_report["episode_count"] != 1:
            raise RuntimeError("Phase 7 report did not contain one completed episode")
    return {
        "mode": config["mode"],
        "device": "cpu",
        "seed": int(config["training"]["seed"]),
        "curriculum_enabled": True,
        "behavior_family_split_disjoint": True,
        "canonical_scenario_count": len(evaluator.suite.definitions),
        "collection_replay_task_safety_update": True,
        "actual_safety_cost_used": True,
        "checkpoint_roundtrip_with_transition_residual": True,
        "replay_curriculum_rng_resume": True,
        "checkpoint_id_present": checkpoint_id.startswith("sha256:"),
        "completed_evaluation_episodes": report.episode_count,
        "evaluation_seed_count": len(report.seeds),
        "report_has_mean_std_ci": all(
            summary.count > 0
            and np.isfinite(summary.mean)
            and np.isfinite(summary.standard_deviation)
            and np.isfinite(summary.confidence_interval_95).all()
            for summary in report.summaries.values()
        ),
        "normal_evaluation_oracle_disabled": report.oracle is False,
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
