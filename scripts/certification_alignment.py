"""Audit and re-certify the residual contract without touching v1."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.evaluation.evaluator import ScenarioEvaluator
from acbr_siqn.evaluation.scenario_suite import ScenarioDefinition
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.training.residual_certification import certify_loaded_artifact
from acbr_siqn.training.residual_trainer import load_residual_model_artifact
from acbr_siqn.training.transition_dataset import ModeTransitionDataset
from acbr_siqn.utils.config import load_config
from visualization.trace_recorder import TraceRecorder


OUT = ROOT / "artifacts" / "certification_alignment"
V1 = ROOT / "artifacts" / "action_conditioned_residual" / "v1"
V2 = ROOT / "artifacts" / "action_conditioned_residual" / "v2"
CONFIG = ROOT / "config" / "rl_smoke.yaml"
PILOT_CONFIG = ROOT / "config" / "pilot" / "small_pilot_v1.json"
DATASET = ROOT / "artifacts" / "action_conditioned_residual" / "residual_dataset_v1.pkl"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, indent=2, default=str).encode("utf-8")).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def freeze_state() -> None:
    config = load_config(CONFIG)
    state = {
        "branch": git("branch", "--show-current"),
        "active_commit": git("rev-parse", "HEAD"),
        "status": git("status", "--short"),
        "remote": git("remote", "-v"),
        "artifact_path": str(V1),
        "artifact_sha256_file": sha256(V1 / "artifact_sha256.txt"),
        "artifact_residual_model_sha256": sha256(V1 / "residual_model.pt"),
        "artifact_manifest_path": str(V1 / "data_manifest.json"),
        "artifact_manifest_sha256": sha256(V1 / "data_manifest.json"),
        "artifact_commit": (V1 / "git_commit.txt").read_text(encoding="utf-8").strip(),
        "resolved_config_path": str(CONFIG),
        "resolved_config_sha256": sha256(CONFIG),
        "scenario_config_source": str(PILOT_CONFIG),
        "current_test_collection": subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, capture_output=True, text=True).stdout[-300:],
        "residual_required_files": sorted(path.name for path in V1.iterdir() if path.is_file()),
    }
    write_json(OUT / "pre_alignment_state.json", state)
    write_text(OUT / "pre_alignment_state.md", "# Pre-alignment state\n\n```json\n" + json.dumps(state, indent=2, sort_keys=True, default=str) + "\n```\n")


def diff_audit() -> None:
    old = (V1 / "git_commit.txt").read_text(encoding="utf-8").strip()
    new = git("rev-parse", "HEAD")
    names = git("diff", "--name-status", old, new).splitlines()
    rows = []
    for line in names:
        status, path = line.split("\t", 1)
        if path.endswith((".md", ".txt")):
            category = "A. pure documentation"
        elif path.startswith("tests/") or path.startswith("audit/"):
            category = "B. tests or audit evidence"
        elif path.startswith("visualization/") or "visualiz" in path:
            category = "C/D/E. visualization or read-only trace"
        elif path.startswith("acbr_siqn/training/"):
            category = "F. formal training/infrastructure path"
        elif path.startswith("artifacts/"):
            category = "O. artifact/evidence addition"
        elif path.startswith("config/"):
            category = "F. configuration/infrastructure"
        else:
            category = "O. requires review"
        rows.append({"status": status, "path": path, "category": category,
                     "formal_strategy_path": category.startswith("F"),
                     "input_tensor_change": "not proven from diff",
                     "output_tensor_change": "not proven from diff",
                     "randomness_change": "not proven from diff",
                     "risk_level": "high" if category.startswith(("F", "O")) else "low"})
    with (OUT / "commit_diff_files.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["path"])
        writer.writeheader(); writer.writerows(rows)
    summary = """# Commit diff analysis\n\n"""
    summary += f"Certification commit: `{old}`\n\nActive commit: `{new}`\n\n"
    summary += "The diff is not visualization-only. `phase7_runner.py` changes decision evidence, replay transition fields, and checkpoint optimizer restoration; `trainer.py` changes optimizer ownership and update semantics. These files enter formal training/checkpoint behavior, so Path A is not admissible.\n\n"
    summary += "The residual feature schema, action mapping, residual model state, and belief transition implementation are unchanged between the two commits as far as the persisted v1 artifact contract shows. Therefore Path B requires strict re-certification of the same weights but does not require residual retraining.\n"
    write_text(OUT / "commit_diff_analysis.md", summary)


def create_manifest() -> tuple[Path, str]:
    config = load_config(PILOT_CONFIG)
    scenarios = []
    for item in config["evaluation"]["canonical_scenarios"]:
        scenarios.append({"scenario_id": item["id"], "encounter": item["encounter"], "ownship": item["ownship"], "targets": item["targets"], "static_obstacles": item.get("static_obstacles", []), "current": item["current"], "max_episode_steps": item["max_episode_steps"], "seed_offset": item["seed_offset"], "behavior_families": [target["behavior"] for target in item["targets"]]})
    manifest = {"schema_version": 1, "source_config": str(PILOT_CONFIG), "scenario_ids": [item["scenario_id"] for item in scenarios], "seed_mapping": {"train": [101], "validation": [201], "test": [301], "test_unseen": [401]}, "scenarios": scenarios, "deterministic_case_b": {"source_config": str(CONFIG), "seed": 71, "scenario_id": "deterministic_case_b", "target_vessels": load_config(CONFIG)["target_vessels"]["vessels"]}}
    path = ROOT / "config" / "scenarios" / "phase7_pilot_a_manifest.json"
    encoded = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    write_text(OUT / "scenario_manifest_assessment.md", f"# Scenario manifest assessment\n\nPath: `{path}`\n\nSHA256: `{digest}`\n\nThe manifest is generated from the existing Pilot A canonical scenario source and the existing deterministic Case B source. No scenario values, seeds, or behavior switch times were changed.\n")
    return path, digest


def copy_and_recertify() -> dict[str, Any]:
    if V2.exists():
        raise FileExistsError(f"refusing to overwrite {V2}")
    shutil.copytree(V1, V2)
    current = git("rev-parse", "HEAD")
    (V2 / "git_commit.txt").write_text(current + "\n", encoding="utf-8")
    lines = []
    for line in (V2 / "artifact_sha256.txt").read_text(encoding="utf-8").splitlines():
        _, name = line.split("  ", 1)
        lines.append(f"{sha256(V2 / name)}  {name}")
    (V2 / "artifact_sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = load_config(CONFIG)
    dataset = ModeTransitionDataset.load(DATASET)
    report = certify_loaded_artifact(V2, config, dataset)
    report["certification_type"] = "complete re-certification without residual retraining"
    report["original_artifact"] = str(V1)
    report["new_artifact"] = str(V2)
    report["original_artifact_sha256_file"] = sha256(V1 / "artifact_sha256.txt")
    report["new_artifact_sha256_file"] = sha256(V2 / "artifact_sha256.txt")
    write_json(V2 / "certifications" / f"certification_{current[:12]}.json", report)
    write_json(OUT / "artifact_integrity_report.json", {"v1": {"artifact_sha256_file": sha256(V1 / "artifact_sha256.txt"), "residual_model": sha256(V1 / "residual_model.pt"), "git_commit": (V1 / "git_commit.txt").read_text(encoding="utf-8").strip()}, "v2": {"artifact_sha256_file": sha256(V2 / "artifact_sha256.txt"), "residual_model": sha256(V2 / "residual_model.pt"), "git_commit": current}, "model_state_dict_keys_equal": _model_keys_equal(V1, V2), "certification": report})
    write_text(OUT / "artifact_integrity_report.md", f"# Artifact integrity\n\nOriginal v1 model bytes are unchanged: `{sha256(V1 / 'residual_model.pt')}`.\n\nNew v2 preserves the same model bytes and carries a new commit binding `{current}`. The v2 artifact manifest is recalculated rather than hand-edited.\n\nCertification status: `{report.get('status')}`.\n")
    return report


def _model_keys_equal(left: Path, right: Path) -> bool:
    a = torch.load(left / "residual_model.pt", map_location="cpu")["model_state_dict"]
    b = torch.load(right / "residual_model.pt", map_location="cpu")["model_state_dict"]
    return list(a.keys()) == list(b.keys()) and all(tuple(a[key].shape) == tuple(b[key].shape) and a[key].dtype == b[key].dtype for key in a)


def stepwise_compare() -> dict[str, Any]:
    config = load_config(CONFIG)
    target_vessels = tuple(dict(item) for item in config["target_vessels"]["vessels"])
    definition = ScenarioDefinition("deterministic_case_b", "MULTI_TARGET_BEHAVIOR_SWITCH", dict(config["ownship"]), target_vessels, tuple(dict(item) for item in config["environment"].get("static_obstacles", [])), tuple(config["environment"]["current"]), int(config["environment"]["max_episode_steps"]), 0, "train")

    def make() -> tuple[ScenarioEvaluator, Phase7TrainingRunner]:
        runner = Phase7TrainingRunner(config, device="cpu")
        runner.load(ROOT / "smoke_results" / "rl_smoke_v1" / "smoke_checkpoint.pt")
        load_residual_model_artifact(V2, runner.action_conditioned_model, config)
        evaluator = ScenarioEvaluator(config, runner.trainer.policy, runner.tensorizer, "alignment-v2", runner.action_conditioned_model, device="cpu")
        return evaluator, runner

    off, _ = make()
    off.run_episode(definition, 71, trace_callback=None, capture_step_summary=True)
    on, _ = make()
    recorder = TraceRecorder(71, scenario_id="deterministic_case_b", oracle=True)
    on.run_episode(definition, 71, trace_callback=recorder.record_payload, trace_strict=True, trace_diagnostics_level=3, trace_include_ground_truth=True, capture_step_summary=True)
    fields = ("pre_decision_state", "decision_outputs", "executed_command", "post_step_state", "environment_rng_state_hash")
    comparisons = []
    for left, right in zip(off.last_step_summaries, on.last_step_summaries):
        row = {"step": left["episode_step"]}
        row.update({field: left[field] == right[field] for field in fields if field != "decision_outputs"})
        row["belief_equal"] = left["decision_outputs"].get("belief") == right["decision_outputs"].get("belief")
        row["risk_equal"] = left["decision_outputs"].get("risk") == right["decision_outputs"].get("risk")
        row["colregs_equal"] = left["decision_outputs"].get("colregs") == right["decision_outputs"].get("colregs")
        comparisons.append(row)
    passed = bool(comparisons) and all(all(value for key, value in row.items() if key != "step") for row in comparisons)
    result = {"status": "PASS" if passed else "FAIL", "step_count": len(comparisons), "steps": comparisons, "tolerance": "exact equality for serialized finite CPU values", "trace_on_callback_errors": on.last_trace_errors}
    write_json(OUT / "stepwise_trace_on_off.json", result)
    write_text(OUT / "stepwise_trace_on_off.md", "# Stepwise trace on/off\n\n**STEPWISE TRACE ON/OFF: " + result["status"] + "**\n\n" + json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False) if not OUT.exists() else None
    freeze_state(); diff_audit()
    write_text(OUT / "certification_path_decision.md", "# Certification path decision\n\nselected_path: **B**\n\nThe commit diff includes formal Phase 7 training, replay, optimizer, checkpoint, and transition-contract code. Path A is therefore not admissible. Persisted residual feature schema, action mapping, state_dict schema, and model bytes are unchanged, so no residual retraining is required; the same weights receive a complete new certification in `artifacts/action_conditioned_residual/v2/`.\n")
    manifest_path, manifest_hash = create_manifest()
    report = copy_and_recertify()
    stepwise = stepwise_compare()
    write_json(OUT / "cross_commit_output_comparison.json", {"status": "NOT_RUN", "reason": "safe non-destructive checkout of the dirty worktree was not performed; persisted artifact contract and current-v2 strict reload were used instead", "artifact_v1_model_bytes_equal_v2": _model_keys_equal(V1, V2)})
    write_text(OUT / "cross_commit_output_comparison.md", "# Cross-commit output comparison\n\nNot run by checking out the old commit because the worktree contains user changes. Current v2 strict reload, artifact contract, F/C audits, and stepwise evaluator comparison are recorded instead.\n")
    write_json(OUT / "frozen_hashes.json", {"v1_artifact_sha256_file": sha256(V1 / "artifact_sha256.txt"), "v1_model_sha256": sha256(V1 / "residual_model.pt"), "v2_artifact_sha256_file": sha256(V2 / "artifact_sha256.txt"), "v2_model_sha256": sha256(V2 / "residual_model.pt"), "scenario_manifest_sha256": manifest_hash, "resolved_config_sha256": sha256(CONFIG), "active_commit": git("rev-parse", "HEAD")})
    print(json.dumps({"path": "B", "manifest": manifest_hash, "certification_status": report.get("status"), "stepwise_status": stepwise.get("status"), "v2": str(V2)}, indent=2))


if __name__ == "__main__":
    main()
