"""Run one deterministic, smoke-checkpoint evaluation episode and render Figures 1-5."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.evaluation.evaluator import ScenarioEvaluator
from acbr_siqn.evaluation.scenario_suite import ScenarioDefinition
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.utils.config import load_config
from visualization.episode_dashboard import build_dashboard
from visualization.colregs_panel import build_colregs_panel
from visualization.events import detect_events
from visualization.export_utils import export_figure, sha256_json
from visualization.paper_figures import (
    figure1_encounter, figure2_decision_snapshots, figure3_belief_evolution,
    figure4_risk_matrix, figure5_causal_chain,
)
from visualization.trace_recorder import TraceRecorder


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "rl_smoke.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "smoke_results" / "rl_smoke_v1" / "smoke_checkpoint.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "visualization_examples")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--manifest", type=Path, default=ROOT / "config" / "scenarios" / "phase7_pilot_a_manifest.json")
    args = parser.parse_args()

    config = load_config(args.config)
    manifest_hash = file_sha256(args.manifest) if args.manifest.is_file() else "not_available"
    runner = Phase7TrainingRunner(config, device="cpu")
    checkpoint_metadata = runner.load(args.checkpoint)
    targets = tuple(dict(item) for item in config["target_vessels"]["vessels"])
    definition = ScenarioDefinition(
        scenario_id="deterministic_case_b",
        encounter="MULTI_TARGET_BEHAVIOR_SWITCH",
        ownship=dict(config["ownship"]),
        targets=targets,
        static_obstacles=tuple(dict(item) for item in config["environment"].get("static_obstacles", [])),
        current=tuple(float(value) for value in config["environment"]["current"]),
        max_episode_steps=int(config["environment"]["max_episode_steps"]),
        seed_offset=0,
        partition="train",
    )
    evaluator = ScenarioEvaluator(
        config, runner.trainer.policy, runner.tensorizer,
        checkpoint_metadata["checkpoint_id"],
        action_conditioned_model=runner.action_conditioned_model,
        device="cpu",
    )
    metadata = {
        "status": "ENGINEERING VALIDATION ONLY",
        "scientific_result": False,
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_id": checkpoint_metadata["checkpoint_id"],
        "config_hash": sha256_json(config),
        "manifest_hash": manifest_hash,
        "residual_artifact_hash": file_sha256(ROOT / "artifacts" / "action_conditioned_residual" / "v1" / "artifact_sha256.txt"),
        "seed": args.seed,
        "scenario_id": definition.scenario_id,
        "behavior_family": "+".join(sorted(definition.behavior_families)),
        "device": "cpu",
        "git_commit": checkpoint_metadata["git_commit_hash"],
        "trace_diagnostics_level": 3,
        "trace_include_ground_truth": True,
        "ship_domain": dict(config["ship_domain"]),
        "deterministic_settings": {"environment_spawn_jitter": 0.0, "trace_strict": True},
    }
    recorder = TraceRecorder(
        args.seed, scenario_id=definition.scenario_id,
        behavior_family=metadata["behavior_family"],
        episode_id="deterministic_case_b_smoke_checkpoint",
        oracle=True, metadata=metadata,
    )
    evaluator.run_episode(
        definition, args.seed, oracle=False,
        trace_callback=recorder.record_payload,
        trace_strict=True, trace_diagnostics_level=3,
        trace_include_ground_truth=True,
    )
    trace = recorder.snapshot()
    trace.metadata["ship_domain"] = dict(config["ship_domain"])
    events = detect_events(
        trace,
        unknown_threshold=float(config["evaluation"]["switch_probability_threshold"]),
        switch_probability_threshold=float(config["evaluation"]["switch_probability_threshold"]),
    )
    trace_dir = args.output / "traces" / "deterministic_case_b"
    paper_dir = args.output / "paper" / "deterministic_case_b"
    diagnostic_dir = args.output / "diagnostic" / "deterministic_case_b"
    trace_dir.mkdir(parents=True, exist_ok=True); paper_dir.mkdir(parents=True, exist_ok=True); diagnostic_dir.mkdir(parents=True, exist_ok=True)
    (trace_dir / "episode_trace.json").write_text(trace.to_json(), encoding="utf-8")
    with (trace_dir / "episode_trace.jsonl").open("w", encoding="utf-8") as stream:
        for step in trace.steps:
            stream.write(json.dumps(step.to_dict(), sort_keys=True) + "\n")
    (trace_dir / "episode_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    (trace_dir / "detected_events.json").write_text(json.dumps(events, indent=2, sort_keys=True), encoding="utf-8")
    figures = {
        "figure_01_encounter_overview": figure1_encounter(trace, events=events),
        "figure_02_shift_snapshots": figure2_decision_snapshots(trace, event_steps=sorted({int(item["step"]) for item in events})),
        "figure_03_belief_evolution": figure3_belief_evolution(trace),
        "figure_04_action_risk_matrix": figure4_risk_matrix(trace),
        "figure_05_causal_chain": figure5_causal_chain(trace, events=events),
    }
    for name, figure in figures.items():
        export_figure(figure, paper_dir / name, config=config, seed=args.seed, scenario_id=definition.scenario_id, manifest_hash=manifest_hash, residual_artifact_hash=file_sha256(ROOT / "artifacts" / "action_conditioned_residual" / "v2" / "artifact_sha256.txt"))
        plt.close(figure)
    dashboard = build_dashboard(trace)
    dashboard.savefig(diagnostic_dir / "episode_dashboard.png", dpi=180, bbox_inches="tight")
    plt.close(dashboard)
    colregs = build_colregs_panel(trace)
    colregs.savefig(diagnostic_dir / "colregs_panel.png", dpi=180, bbox_inches="tight")
    plt.close(colregs)
    (trace_dir / "trace_validation.json").write_text(json.dumps({
        "step_count": len(trace.steps), "callback_errors": evaluator.last_trace_errors,
        "all_steps_have_post_state": all(bool(step.outcome) for step in trace.steps),
        "all_risk_vectors_have_15_actions": all(isinstance(step.risk, dict) and len(step.risk.get("short_term_cvar", [])) == 15 for step in trace.steps),
        "engineering_validation_only": True,
    }, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "ENGINEERING VALIDATION ONLY", "trace": str(trace_dir), "paper": str(paper_dir), "steps": len(trace.steps), "events": len(events)}, indent=2))


if __name__ == "__main__":
    main()
