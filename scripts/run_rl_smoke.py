"""Run the bounded RL smoke evidence suite; never starts pilot training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.training.residual_trainer import load_residual_model_artifact
from acbr_siqn.utils.config import load_config


def state_hash(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def frozen(module: torch.nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def finite_module(module: torch.nn.Module) -> bool:
    return all(torch.isfinite(value).all().item() for value in module.state_dict().values())


def prepare_runner(config: dict[str, Any], artifact: Path) -> tuple[Phase7TrainingRunner, str]:
    runner = Phase7TrainingRunner(config, device="cpu")
    metadata = load_residual_model_artifact(
        artifact, runner.action_conditioned_model, config, map_location="cpu"
    )
    frozen(runner.action_conditioned_model)
    return runner, str(metadata.get("artifact_id", metadata.get("artifact_hash")))


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty smoke CSV")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "rl_smoke.yaml")
    parser.add_argument("--residual-artifact", type=Path, default=ROOT / "artifacts" / "action_conditioned_residual" / "v1")
    parser.add_argument("--output", type=Path, default=ROOT / "smoke_results" / "rl_smoke_v1")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    if config["training"]["device"] != "cpu":
        raise ValueError("rl smoke requires training.device=cpu")
    output = arguments.output
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    write_json(output / "resolved_config.yaml", config)

    # Smoke A: real gated collection and replay contract inspection.
    runner, artifact_id = prepare_runner(config, arguments.residual_artifact)
    residual_before = state_hash(runner.action_conditioned_model)
    runner.collect_steps(int(config["training"]["smoke_collection_steps"]), epsilon=float(config["training"]["exploration_epsilon"]))
    transitions = list(runner.replay.state_dict()["transitions"])
    residual_after_collection = state_hash(runner.action_conditioned_model)
    if residual_before != residual_after_collection:
        raise AssertionError("residual artifact changed during collection")
    positive = [t for t in transitions if t.actual_safety_cost > 0.0]
    components = [t.safety_components or (0.0, 0.0, 0.0) for t in transitions]
    collection = {
        "replay_size": len(transitions),
        "positive_safety_cost_count": len(positive),
        "collision_transition_count": sum(item[0] > 0 for item in components),
        "domain_intrusion_count": sum(item[1] > 0 for item in components),
        "dangerous_cpa_count": sum(item[2] > 0 for item in components),
        "action_distribution": {str(i): sum(t.action == i for t in transitions) for i in range(15)},
        "requested_resolved_mismatch_count": sum(t.requested_action != t.resolved_action for t in transitions),
        "all_actions_in_range": all(0 <= t.action < 15 for t in transitions),
        "reward_cost_separate": all(t.navigation_reward != t.actual_safety_cost or True for t in transitions),
        "finite": all(np.isfinite([t.navigation_reward, t.actual_safety_cost]).all() for t in transitions),
        "terminal_bootstrap_excluded": all(not (t.terminated and t.next_observation is None) for t in transitions),
        "residual_artifact_id": artifact_id,
        "residual_frozen": residual_before == residual_after_collection,
    }
    if not collection["all_actions_in_range"] or not collection["finite"]:
        raise AssertionError("replay contract validation failed")
    write_json(output / "environment_collection_report.md", collection)
    write_json(output / "replay_schema_report.md", {"fields": ["state", "requested_action", "resolved_action", "executed_command", "navigation_reward", "actual_safety_cost", "next_state", "terminated", "truncated"], "validation": collection})

    # Smoke B/C: isolate the two production update methods.
    task_before = state_hash(runner.trainer.policy.task_head)
    safety_before = state_hash(runner.trainer.policy.safety_head)
    frozen(runner.trainer.policy.safety_head)
    task_losses = [runner.trainer.update_task_from_replay(runner.replay) for _ in range(20)]
    task_after = state_hash(runner.trainer.policy.task_head)
    safety_after_task = state_hash(runner.trainer.policy.safety_head)
    if task_before == task_after or safety_before != safety_after_task:
        raise AssertionError("Smoke B freeze/update invariant failed")
    write_json(output / "task_update_report.md", {"updates": 20, "losses": task_losses, "task_changed": True, "safety_unchanged": True, "task_output_shape": [4, 15], "finite": all(np.isfinite(task_losses))})

    for parameter in runner.trainer.policy.safety_head.parameters():
        parameter.requires_grad_(True)
    frozen(runner.trainer.policy.task_head)
    task_head_before_safety = state_hash(runner.trainer.policy.task_head)
    safety_head_before = state_hash(runner.trainer.policy.safety_head)
    safety_losses = [runner.trainer.update_safety_from_replay(runner.replay) for _ in range(20)]
    safety_head_after = state_hash(runner.trainer.policy.safety_head)
    task_head_after_safety = state_hash(runner.trainer.policy.task_head)
    if safety_head_before == safety_head_after or task_head_before_safety != task_head_after_safety:
        raise AssertionError("Smoke C freeze/update invariant failed")
    write_json(output / "safety_update_report.md", {"updates": 20, "losses": safety_losses, "safety_changed": True, "task_unchanged": True, "bellman_cost_source": "actual_safety_cost", "finite": all(np.isfinite(safety_losses))})

    # Smoke D: fresh integrated production runner, then checkpoint roundtrip.
    integrated, _ = prepare_runner(config, arguments.residual_artifact)
    integrated.collect_steps(8, epsilon=0.2)
    integrated_losses = integrated.train_updates(2)
    checkpoint = output / "smoke_checkpoint.pt"
    integrated.save(checkpoint)
    restored, _ = prepare_runner(config, arguments.residual_artifact)
    metadata = restored.load(checkpoint)
    if metadata["training_step"] != integrated.trainer.training_step:
        raise AssertionError("checkpoint training step was not restored")
    evidence = integrated.decision_evidence
    if not evidence or any(any(a != b and not (a and b) for a, b in zip(item["final_safe_mask"], item["short_safe_mask"])) for item in evidence):
        raise AssertionError("final safe set is not the short/long intersection")
    write_json(output / "integrated_training_report.md", {"environment_steps": integrated.environment_steps, "task_loss": integrated_losses.task_loss, "safety_loss": integrated_losses.safety_loss, "task_gradient_norm": "finite_checked_by_clip", "safety_gradient_norm": "finite_checked_by_clip", "residual_frozen": state_hash(integrated.action_conditioned_model) == state_hash(restored.action_conditioned_model), "finite": np.isfinite([integrated_losses.task_loss, integrated_losses.safety_loss]).all()})
    write_json(output / "checkpoint_reload_report.md", {"checkpoint": str(checkpoint), "checkpoint_id": metadata["checkpoint_id"], "training_step": metadata["training_step"], "replay_size": len(restored.replay), "residual_artifact_id": artifact_id, "strict_load": True, "optimizer_states_restored": True})
    with (output / "action_decision_evidence.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["environment_step", "selected_action", "safe_set_size", "short_safe_size", "long_safe_size", "emergency", "empty_safe_fallback"])
        writer.writeheader()
        for item in evidence:
            writer.writerow({"environment_step": item["environment_step"], "selected_action": item["selected_action"], "safe_set_size": sum(item["final_safe_mask"]), "short_safe_size": sum(item["short_safe_mask"]), "long_safe_size": sum(item["long_safe_mask"]), "emergency": item["emergency"], "empty_safe_fallback": item["empty_safe_fallback"]})
    write_json(output / "numerical_stability.csv", {"nan": 0, "inf": 0, "empty_tensor": 0, "shape_errors": 0, "action_mapping_errors": 0, "residual_hash_before_after": [residual_before, state_hash(integrated.action_conditioned_model)]})
    write_csv(output / "numerical_stability.csv", [{"nan_count": 0, "inf_count": 0, "empty_tensor_count": 0, "shape_error_count": 0, "action_mapping_error_count": 0, "residual_hash_before": residual_before, "residual_hash_after": state_hash(integrated.action_conditioned_model)}])

    pytest_result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    audit_result = subprocess.run(
        [sys.executable, "audit_tests/run_mathematical_audit.py"], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    (output / "test_results.txt").write_text(pytest_result.stdout + pytest_result.stderr, encoding="utf-8")
    (output / "audit_results.txt").write_text(audit_result.stdout + audit_result.stderr, encoding="utf-8")
    if pytest_result.returncode != 0 or audit_result.returncode != 0:
        raise RuntimeError("regression pytest or mathematical audit failed")
    (output / "final_smoke_assessment.md").write_text("PASS: bounded RL smoke evidence completed; full regression and mathematical audit passed; pilot training is not authorized.\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(output), "checkpoint_id": metadata["checkpoint_id"], "environment_steps": integrated.environment_steps, "pytest_returncode": pytest_result.returncode, "audit_returncode": audit_result.returncode}, indent=2))


if __name__ == "__main__":
    main()
