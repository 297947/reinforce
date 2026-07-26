"""Evaluate safe-change over-avoidance on the frozen fixed-suite scenarios."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tmi_iqn.config import load_config
from tmi_iqn.experiment import TMIExperiment
from tmi_iqn.logging import git_value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    experiment = TMIExperiment(
        config,
        run_directory=output / "evaluation_runtime",
        resume_checkpoint=arguments.checkpoint,
    )
    scenarios = [
        scenario
        for scenario in experiment.fixed_evaluation_scenarios
        if scenario.metadata.scenario_family == "safe_change"
    ]
    ratio_threshold = float(
        config["multitarget_gate"].get("over_avoidance_path_ratio", 1.15)
    )
    rows = []
    try:
        for scenario in scenarios:
            experiment.fixed_evaluation_scenarios = (scenario,)
            metrics = experiment._evaluate(1)
            start = np.asarray(scenario.ownship["start"], dtype=np.float64)
            goal = np.asarray(scenario.ownship["goal"], dtype=np.float64)
            direct_distance = float(np.linalg.norm(goal - start))
            maximum_speed = max(float(config["ownship"]["max_speed"]), 1e-8)
            direct_time_lower_bound = direct_distance / maximum_speed
            path_ratio = metrics["path_length"] / max(direct_distance, 1e-8)
            rows.append(
                {
                    "scenario_id": scenario.metadata.scenario_id,
                    "scenario_seed": scenario.metadata.scenario_seed,
                    "success": metrics["success_rate"],
                    "collision": metrics["collision_rate"],
                    "minimum_distance": metrics["min_distance"],
                    "path_length": metrics["path_length"],
                    "navigation_time": metrics["navigation_time"],
                    "cumulative_turn": metrics["cumulative_turn"],
                    "cumulative_speed_change": metrics["cumulative_speed_change"],
                    "direct_distance": direct_distance,
                    "direct_time_lower_bound_at_max_speed": direct_time_lower_bound,
                    "extra_path_length": max(metrics["path_length"] - direct_distance, 0.0),
                    "extra_navigation_time_above_lower_bound": max(
                        metrics["navigation_time"] - direct_time_lower_bound, 0.0
                    ),
                    "path_ratio": path_ratio,
                    "over_avoidance": path_ratio > ratio_threshold,
                }
            )
    finally:
        experiment.logger.close()

    checkpoint = arguments.checkpoint.resolve()
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    def mean(field: str) -> float:
        return float(np.mean([float(row[field]) for row in rows])) if rows else float("nan")

    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest.hexdigest(),
        "git_commit": git_value(["rev-parse", "HEAD"]),
        "git_branch": git_value(["branch", "--show-current"]),
        "diagnostic_only": True,
        "family": "safe_change",
        "episodes": len(rows),
        "over_avoidance_path_ratio": ratio_threshold,
        "success_rate": mean("success"),
        "collision_rate": mean("collision"),
        "minimum_distance": mean("minimum_distance"),
        "path_length": mean("path_length"),
        "navigation_time": mean("navigation_time"),
        "extra_path_length": mean("extra_path_length"),
        "extra_navigation_time_above_lower_bound": mean(
            "extra_navigation_time_above_lower_bound"
        ),
        "cumulative_turn": mean("cumulative_turn"),
        "cumulative_speed_change": mean("cumulative_speed_change"),
        "over_avoidance_rate": mean("over_avoidance"),
        "per_episode": rows,
    }
    (output / "safe_change_gate.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()
