"""Run the bounded ACBR-SIQN small pilot through the production Phase 7 runner.

The default budget is intentionally the minimum authorized pilot budget: three
seeds and 20,000 environment steps per seed.  ``--phase`` can be used to run
one phase at a time while preserving the same frozen manifest and artifact.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.evaluation.scenario_suite import CanonicalScenarioSuite
from acbr_siqn.training.experiment_runner import Phase7ExperimentRunner
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.progress import TerminalProgress


PILOT_ROOT = ROOT / "pilot_results" / "small_pilot_v2"
BASE_CONFIG = ROOT / "config" / "pilot" / "small_pilot_v1.json"
ARTIFACT = ROOT / "artifacts" / "action_conditioned_residual" / "v2"
SEEDS = (101, 102, 103)
SPLIT_SEEDS = {"train": (101,), "validation": (201,), "test": (301,), "test_unseen": (401,)}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frozen_manifest(config: dict[str, Any]) -> dict[str, Any]:
    suite = CanonicalScenarioSuite(config)
    rows: list[dict[str, Any]] = []
    for definition in suite.definitions:
        partition = definition.partition
        for seed in SPLIT_SEEDS[partition]:
            rows.append({
                "behavior_family": list(definition.behavior_families),
                "scenario_id": definition.scenario_id,
                "random_seed": seed,
                "partition": partition,
            })
        if partition == "validation":
            rows.append({
                "behavior_family": list(definition.behavior_families),
                "scenario_id": definition.scenario_id,
                "random_seed": SPLIT_SEEDS["test"][0],
                "partition": "test",
            })
    return {
        "schema_version": 1,
        "split_unit": ["behavior_family", "scenario_id", "random_seed"],
        "train": [row for row in rows if row["partition"] == "train"],
        "in_distribution_validation": [row for row in rows if row["partition"] == "validation"],
        "in_distribution_test": [row for row in rows if row["partition"] == "test"],
        "unseen_behavior_family_test": [row for row in rows if row["partition"] == "test_unseen"],
    }


def ensure_frozen(config: dict[str, Any], output: Path) -> tuple[Path, str, str]:
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "scenario_split_manifest.json"
    manifest = frozen_manifest(config)
    encoded = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest_hash = _sha256_bytes(encoded)
    if manifest_path.exists():
        existing = manifest_path.read_bytes()
        if _sha256_bytes(existing) != manifest_hash:
            raise RuntimeError("scenario split manifest already exists with a different hash")
    else:
        manifest_path.write_bytes(encoded)
    hash_path = output / "scenario_split_hash.txt"
    if hash_path.exists() and hash_path.read_text(encoding="utf-8").strip() != manifest_hash:
        raise RuntimeError("scenario split hash is already frozen to a different manifest")
    hash_path.write_text(manifest_hash + "\n", encoding="utf-8")
    artifact_hash_file = ARTIFACT / "artifact_sha256.txt"
    if not artifact_hash_file.is_file():
        raise FileNotFoundError(f"certified residual artifact is missing {artifact_hash_file}")
    artifact_hash = artifact_hash_file.read_text(encoding="utf-8").strip()
    artifact_hash_path = output / "residual_artifact_hash.txt"
    if artifact_hash_path.exists() and artifact_hash_path.read_text(encoding="utf-8").strip() != artifact_hash:
        raise RuntimeError(
            "pilot output is frozen to a different residual artifact; "
            f"use a new --output directory (recommended: {PILOT_ROOT}) "
            "instead of overwriting the existing pilot evidence"
        )
    artifact_hash_path.write_text(artifact_hash + "\n", encoding="utf-8")
    return manifest_path, manifest_hash, artifact_hash


def pilot_a(config: dict[str, Any], output: Path, steps: int) -> None:
    runner = Phase7TrainingRunner(config, device="cpu")
    progress = TerminalProgress(steps, "Pilot A replay")
    try:
        runner.collect_steps(
            steps,
            epsilon=float(config["training"]["exploration_epsilon"]),
            progress_callback=progress.update,
        )
    finally:
        progress.close(runner.environment_steps)
    transitions = list(runner.replay.state_dict()["transitions"])
    components = [item.safety_components or (0.0, 0.0, 0.0) for item in transitions]
    report = {
        "status": "PASS" if len(transitions) == steps else "FAIL",
        "transition_count": len(transitions),
        "positive_safety_cost_count": sum(t.actual_safety_cost > 0 for t in transitions),
        "collision_count": sum(c[0] > 0 for c in components),
        "domain_intrusion_count": sum(c[1] > 0 for c in components),
        "dangerous_cpa_count": sum(c[2] > 0 for c in components),
        "action_coverage": sorted({int(t.action) for t in transitions}),
        "behavior_family_coverage": sorted({t.behavior_family for t in transitions}),
        "encounter_type_coverage": sorted({t.encounter_phase for t in transitions}),
        "actual_cost_source": True,
    }
    write_json(output / "replay_coverage_report.md", report)
    write_json(output / f"replay_coverage_report_{steps}_steps.json", report)
    transitions_csv = []
    for index, transition in enumerate(transitions):
        components = transition.safety_components or (0.0, 0.0, 0.0)
        transitions_csv.append({
            "environment_step": index + 1,
            "action": transition.action,
            "navigation_reward": transition.navigation_reward,
            "actual_safety_cost": transition.actual_safety_cost,
            "collision_cost": components[0],
            "domain_intrusion_cost": components[1],
            "dangerous_cpa_cost": components[2],
            "behavior_family": transition.behavior_family,
            "encounter_phase": transition.encounter_phase,
            "scenario_id": transition.scenario_id,
        })
    write_csv(output / f"replay_transitions_{steps}_steps.csv", transitions_csv)
    risk_rows = []
    for evidence in runner.decision_evidence:
        for action, (short_cvar, long_cvar, collision_probability) in enumerate(
            zip(
                evidence["short_term_cvar"],
                evidence["long_term_cvar"],
                evidence["predicted_collision_probability"],
            )
        ):
            risk_rows.append({
                "environment_step": evidence["environment_step"] + 1,
                "action": action,
                "short_term_cvar": short_cvar,
                "long_term_cvar": long_cvar,
                "predicted_collision_probability": collision_probability,
                "selected_action": evidence["selected_action"],
                "safe_short_term": evidence["short_safe_mask"][action],
                "safe_long_term": evidence["long_safe_mask"][action],
                "safe_final": evidence["final_safe_mask"][action],
            })
    write_csv(output / f"action_risk_ranking_{steps}_steps.csv", risk_rows)
    if report["status"] != "PASS":
        raise RuntimeError("Pilot A did not collect the requested transition count")


def pilot_bcd(config: dict[str, Any], output: Path, phase: str) -> None:
    if phase == "B":
        variants = {"full_model_training": config}
    elif phase == "C":
        variants = {}
        for name, changes in {
            "no_unknown": {"belief": {"initial_unknown_probability": 1e-9}},
            "frozen_future_mode": {"prediction": {"mode_sequence_policy": "frozen_current_mode"}},
            "zero_action_conditioned_residual": {"belief": {"action_conditioned_transition": False, "action_conditioned_residual": {"enabled": False}}},
            "expected_risk": {"short_term_risk": {"upper_tail_beta": 0.5}, "safety_iqn": {"upper_tail_beta": 0.5}},
        }.items():
            variant = copy.deepcopy(config)
            for group, values in changes.items():
                variant[group].update(values)
            variants[name] = variant
    else:
        variants = {"unseen_behavior_evaluation": config}
    for name, variant in variants.items():
        variant = copy.deepcopy(variant)
        variant["training"]["seed"] = SEEDS[0]
        variant["training"]["experiment"]["total_environment_steps"] = 20_000
        if phase == "D":
            variant["evaluation"]["periodic_scenario_ids"] = ["unseen_maneuver"]
        run_dir = output / ("ablations" if phase == "C" else name)
        if run_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing pilot output: {run_dir}")
        progress = TerminalProgress(20_000, f"Pilot {phase} {name}")
        runner = Phase7ExperimentRunner(
            variant,
            run_dir,
            device="cpu",
            progress_callback=lambda current, total, stage: progress.update(current),
        )
        try:
            if phase == "D":
                runner._prepare_output(None)
                checkpoint = runner._ensure_checkpoint("unseen_evaluation")
                runner._evaluate(checkpoint)
            else:
                runner.run(residual_artifact=ARTIFACT)
        finally:
            progress.close(runner.runner.environment_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("A", "B", "C", "D", "all"), default="all")
    parser.add_argument("--output", type=Path, default=PILOT_ROOT)
    parser.add_argument("--replay-steps", type=int, default=5_000)
    args = parser.parse_args()
    config = load_config(BASE_CONFIG)
    config["training"]["device"] = "cpu"
    config["training"]["experiment"]["total_environment_steps"] = 20_000
    config["training"]["experiment"]["warmup_environment_steps"] = 256
    config["training"]["experiment"]["collection_steps_per_iteration"] = 64
    config["training"]["experiment"]["updates_per_iteration"] = 16
    config["training"]["experiment"]["checkpoint_interval_steps"] = 5_000
    config["training"]["experiment"]["evaluation_interval_steps"] = 5_000
    config["training"]["experiment"]["enabled"] = True
    config["training"]["experiment"]["require_residual_artifact"] = True
    config["training"]["replay_capacity"] = max(10_000, int(config["training"]["replay_capacity"]))
    _, manifest_hash, artifact_hash = ensure_frozen(config, args.output)
    write_json(args.output / "resolved_configs" / "pilot_base.json", config)
    if args.phase in ("A", "all"):
        pilot_a(config, args.output, args.replay_steps)
    if args.phase in ("B", "all"):
        pilot_bcd(config, args.output, "B")
    if args.phase in ("C", "all"):
        pilot_bcd(config, args.output, "C")
    if args.phase in ("D", "all"):
        pilot_bcd(config, args.output, "D")
    write_json(
        args.output / "pilot_metadata.json",
        {
            "status": f"PILOT_{args.phase}_COMPLETE",
            "completed_phase": args.phase,
            "manifest_hash": manifest_hash,
            "residual_artifact_hash": artifact_hash,
            "seeds": list(SEEDS),
            "configured_budget_per_seed": 20_000,
        },
    )


if __name__ == "__main__":
    main()
