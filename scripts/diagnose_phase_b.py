"""Read-only Phase B timeout diagnosis from the formal checkpoint.

This script never trains, changes configuration, or writes into the formal run
directory. It replays the configured head-on and starboard-crossing episodes,
captures already-computed decision outputs, and writes diagnostic artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.evaluation.scenario_suite import ScenarioDefinition
from acbr_siqn.evaluation.evaluator import ScenarioEvaluator
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.utils.config import load_config


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _definition(config: dict[str, Any], scenario_id: str) -> ScenarioDefinition:
    item = next(x for x in config["evaluation"]["canonical_scenarios"] if x["id"] == scenario_id)
    return ScenarioDefinition(
        scenario_id=item["id"], encounter=item["encounter"],
        ownship=dict(item["ownship"]), targets=tuple(dict(x) for x in item["targets"]),
        static_obstacles=tuple(dict(x) for x in item["static_obstacles"]),
        current=tuple(float(x) for x in item["current"]),
        max_episode_steps=int(item["max_episode_steps"]),
        seed_offset=int(item["seed_offset"]), partition="train",
    )


def _action_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter(int(r["executed_action"]) for r in rows)
    requested = Counter(int(r["requested_action"]) for r in rows)
    resolved = Counter(int(r["resolved_action"]) for r in rows)
    result = []
    for action in range(15):
        result.append({
            "action": action, "requested_count": requested[action],
            "resolved_count": resolved[action], "executed_count": counts[action],
            "requested_fraction": requested[action] / max(1, len(rows)),
            "executed_fraction": counts[action] / max(1, len(rows)),
        })
    return result


def _flatten_steps(summaries: list[dict[str, Any]], scenario: str, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in summaries:
        state = item["pre_decision_state"]
        own = state["ownship"]
        own_state = own.get("state", [])
        goal = own.get("goal_relative", [])
        targets = state.get("targets", [])
        target = targets[0] if targets else {}
        risk = item["decision_outputs"].get("risk", {})
        colregs = item["decision_outputs"].get("colregs", {})
        executed = item["executed_command"]
        outcome = item["post_step_state"].get("outcome", {})
        short = risk.get("short_term_cvar", [])
        long = risk.get("long_term_cvar", [])
        collision = risk.get("collision_probability", [])
        row = {
            "scenario_id": scenario, "seed": seed, "step_index": item["episode_step"],
            "ownship_x": own_state[0] if len(own_state) > 0 else "not_available",
            "ownship_y": own_state[1] if len(own_state) > 1 else "not_available",
            "ownship_heading": own_state[4] if len(own_state) > 4 else "not_available",
            "ownship_speed": own_state[5] if len(own_state) > 5 else "not_available",
            "distance_to_goal": goal[0] if len(goal) > 0 else "not_available",
            "goal_bearing_error": goal[1] if len(goal) > 1 else "not_available",
            "target_x": target.get("position", ["not_available"])[0],
            "target_y": target.get("position", ["not_available", "not_available"])[1],
            "target_heading": target.get("heading", "not_available"),
            "target_speed": target.get("speed", "not_available"),
            "relative_distance": target.get("distance", "not_available"),
            "dcpa": "not_available", "tcpa": "not_available",
            "requested_action": executed.get("requested_action", "not_available"),
            "resolved_action": executed.get("resolved_action", "not_available"),
            "executed_action": executed.get("executed_action", "not_available"),
            "executed_longitudinal": executed.get("executed_command", {}).get("longitudinal", "not_available"),
            "executed_yaw_rate": executed.get("executed_command", {}).get("yaw_rate", "not_available"),
            "task_q_values": json.dumps(colregs.get("task_q_values", [])),
            "short_term_cvar_vector": json.dumps(short),
            "long_term_cvar_vector": json.dumps(long),
            "collision_probability_vector": json.dumps(collision),
            "A_H": json.dumps([i for i, x in enumerate(risk.get("short_safe_mask", [])) if x]),
            "A_L": json.dumps([i for i, x in enumerate(risk.get("long_safe_mask", [])) if x]),
            "A_safe": json.dumps([i for i, x in enumerate(risk.get("combined_safe_mask", [])) if x]),
            "A_H_size": sum(bool(x) for x in risk.get("short_safe_mask", [])),
            "A_L_size": sum(bool(x) for x in risk.get("long_safe_mask", [])),
            "A_safe_size": sum(bool(x) for x in risk.get("combined_safe_mask", [])),
            "requested_ne_resolved": int(executed.get("requested_action") != executed.get("resolved_action")),
            "safe_set_empty": int(risk.get("empty_safe_set", False)),
            "emergency_fallback": int(risk.get("emergency_fallback", False)),
            "colregs_contexts": json.dumps(colregs.get("contexts", [])),
            "colregs_scores": json.dumps(colregs.get("scores", [])),
            "colregs_phase": json.dumps(colregs.get("contexts", [])),
            "navigation_reward": outcome.get("navigation_reward", "not_available"),
            "actual_safety_cost": outcome.get("actual_safety_cost", "not_available"),
            "terminated": outcome.get("terminated", "not_available"),
            "truncated": outcome.get("truncated", "not_available"),
            "termination_reason": outcome.get("termination_reason", "not_available"),
        }
        rows.append(row)
    return rows


def _plot(rows: list[dict[str, Any]], output: Path, title: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    by_episode: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_episode[(row["scenario_id"], row["seed"])].append(row)
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=False)
    for key, episode in by_episode.items():
        label = f"{key[0]} seed {key[1]}"
        x = [r["step_index"] for r in episode]
        axes[0].plot(x, [r["distance_to_goal"] for r in episode], label=label)
        axes[1].plot(x, [r["executed_action"] for r in episode], label=label)
        axes[2].plot(x, [r["A_safe_size"] for r in episode], label=label)
    axes[0].set_ylabel("distance to goal")
    axes[1].set_ylabel("executed action")
    axes[2].set_ylabel("|A_safe|")
    axes[2].set_xlabel("episode step")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output / "timeout_diagnosis_overview.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "pilot_results/phase_b_formal_seed101/resolved_config.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "pilot_results/phase_b_formal_seed101/checkpoints/step_000020000.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase_b_diagnosis")
    args = parser.parse_args()
    config = load_config(args.config)
    runner = Phase7TrainingRunner(config, device="cpu")
    metadata = runner.load(args.checkpoint)
    evaluator = ScenarioEvaluator(config, runner.trainer.policy, runner.tensorizer,
                                  metadata["checkpoint_id"], runner.action_conditioned_model, device="cpu")
    all_rows: list[dict[str, Any]] = []
    episode_summary: list[dict[str, Any]] = []
    traces: dict[str, Any] = {}
    for scenario_id in ("head_on", "starboard_crossing"):
        definition = _definition(config, scenario_id)
        for seed in config["evaluation"]["seeds"]:
            metrics = evaluator.run_episode(definition, int(seed), capture_step_summary=True,
                                            trace_diagnostics_level=3)
            rows = _flatten_steps(evaluator.last_step_summaries, scenario_id, int(seed))
            all_rows.extend(rows)
            episode_summary.append({"scenario_id": scenario_id, "seed": int(seed),
                                    **metrics.__dict__, "step_count": len(rows),
                                    "action_stats": _action_stats(rows),
                                    "mean_A_H_size": statistics.mean(r["A_H_size"] for r in rows),
                                    "mean_A_L_size": statistics.mean(r["A_L_size"] for r in rows),
                                    "mean_A_safe_size": statistics.mean(r["A_safe_size"] for r in rows),
                                    "requested_resolved_fraction": statistics.mean(r["requested_ne_resolved"] for r in rows),
                                    "empty_safe_set_fraction": statistics.mean(r["safe_set_empty"] for r in rows),
                                    "emergency_fallback_fraction": statistics.mean(r["emergency_fallback"] for r in rows)})
            if scenario_id in traces and traces[scenario_id] is not None:
                pass
            elif scenario_id in ("head_on", "starboard_crossing"):
                traces[scenario_id] = evaluator.last_step_summaries
    args.output.mkdir(parents=True, exist_ok=True)
    fields = list(all_rows[0]) if all_rows else []
    with (args.output / "timeout_step_diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(all_rows)
    with (args.output / "timeout_episode_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["scenario_id", "seed", "success", "collision", "episode_steps", "navigation_return",
                  "mean_A_H_size", "mean_A_L_size", "mean_A_safe_size", "requested_resolved_fraction",
                  "empty_safe_set_fraction", "emergency_fallback_fraction"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for item in episode_summary: writer.writerow({field: item.get(field) for field in fields})
    _write_json(args.output / "timeout_episode_details.json", episode_summary)
    _write_json(args.output / "timeout_traces.json", traces)
    _plot(all_rows, args.output / "figures", "Phase B read-only timeout diagnosis")
    curriculum = config["training"]["curriculum"]
    stage_20k = max(item for item in curriculum["stages"] if int(item["start_step"]) <= 20000)
    report = {
        "status": "ENGINEERING DIAGNOSIS ONLY",
        "checkpoint_id": metadata["checkpoint_id"],
        "config_path": str(args.config), "checkpoint_path": str(args.checkpoint),
        "scenarios": ["head_on", "starboard_crossing"], "seeds": list(config["evaluation"]["seeds"]),
        "episode_count": len(episode_summary), "trace_source": "ScenarioEvaluator.last_step_summaries",
        "risk_recomputed": False, "curriculum_stage_at_20000": stage_20k["name"],
        "curriculum_boundaries": curriculum["stages"],
        "note": "DCPA/TCPA and reward component breakdown are unavailable in the current trace payload; they are marked not_available rather than recomputed in plotting code.",
    }
    _write_json(args.output / "diagnosis_metadata.json", report)
    (args.output / "diagnosis_stdout.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
