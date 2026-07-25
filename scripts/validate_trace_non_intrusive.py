"""Compare the same deterministic evaluation with tracing disabled/enabled."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.evaluation.evaluator import ScenarioEvaluator
from acbr_siqn.evaluation.scenario_suite import ScenarioDefinition
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.utils.config import load_config
from visualization.trace_recorder import TraceRecorder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "rl_smoke.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "smoke_results" / "rl_smoke_v1" / "smoke_checkpoint.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "visualization_examples" / "validation")
    args = parser.parse_args()
    config = load_config(args.config)

    def definition() -> ScenarioDefinition:
        return ScenarioDefinition(
            scenario_id="deterministic_case_b", encounter="MULTI_TARGET_BEHAVIOR_SWITCH",
            ownship=dict(config["ownship"]),
            targets=tuple(dict(item) for item in config["target_vessels"]["vessels"]),
            static_obstacles=tuple(dict(item) for item in config["environment"].get("static_obstacles", [])),
            current=tuple(config["environment"]["current"]),
            max_episode_steps=int(config["environment"]["max_episode_steps"]), seed_offset=0, partition="train",
        )

    def evaluator() -> ScenarioEvaluator:
        runner = Phase7TrainingRunner(config, device="cpu")
        metadata = runner.load(args.checkpoint)
        return ScenarioEvaluator(config, runner.trainer.policy, runner.tensorizer, metadata["checkpoint_id"], runner.action_conditioned_model, device="cpu")

    baseline = evaluator().run_episode(definition(), 71, oracle=False)
    recorder = TraceRecorder(71, scenario_id="deterministic_case_b", oracle=True)
    traced_evaluator = evaluator()
    traced = traced_evaluator.run_episode(definition(), 71, oracle=False, trace_callback=recorder.record_payload, trace_strict=True, trace_diagnostics_level=3, trace_include_ground_truth=True)
    comparable = ["collision", "success", "navigation_return", "path_length", "episode_steps", "mean_colregs_violation_score", "selected_risk_percentile"]
    comparison = {field: {"trace_off": getattr(baseline, field), "trace_on": getattr(traced, field), "equal": getattr(baseline, field) == getattr(traced, field)} for field in comparable}
    payload = {"status": "PASS" if all(item["equal"] for item in comparison.values()) else "FAIL", "comparison": comparison, "callback_errors": traced_evaluator.last_trace_errors, "step_count_trace_on": len(recorder.snapshot().steps), "note": "trace-off run compares deterministic evaluator outputs; step-level outputs are archived by the trace-on run and are not reimplemented by the renderer."}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "non_intrusive_comparison.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# Non-intrusive comparison", "", f"Status: **{payload['status']}**", "", "| Field | trace off | trace on | equal |", "|---|---:|---:|---:|"]
    lines.extend(f"| {field} | {item['trace_off']} | {item['trace_on']} | {item['equal']} |" for field, item in comparison.items())
    (args.output / "non_intrusive_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.output / "figure_data_provenance.md").write_text("All paper figures are generated offline from visualization_examples/traces/deterministic_case_b/episode_trace.json and formal evaluator outputs. No renderer recomputes risk or samples trajectories.\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
