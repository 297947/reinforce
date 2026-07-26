"""Frozen-checkpoint diagnostics for randomized multi-target failure families."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tmi_iqn.config import make_environment_config
from tmi_iqn.evaluation import EpisodeMetrics, ScenarioEvaluator
from tmi_iqn.logging import git_value
from tmi_iqn.scenarios import randomize_multitarget_scenario
from tmi_iqn.scenario_audit import _initialize_worker, _validate_worker
from tmi_iqn.training_scenarios import (
    SampledTrainingScenario,
    ScenarioMetadata,
    ScenarioValidation,
    validate_training_scenario,
)


FAMILIES = ("frequent_risk_ranking", "secondary_after_primary")
_EVALUATION_WORKER: ScenarioEvaluator | None = None


def _initialize_evaluation_worker(
    checkpoint: str, gate_config: dict[str, Any]
) -> None:
    global _EVALUATION_WORKER
    _EVALUATION_WORKER = ScenarioEvaluator(checkpoint, gate_config=gate_config)


def _evaluate_worker(task):
    scenario, scenario_seed = task
    assert _EVALUATION_WORKER is not None
    return _EVALUATION_WORKER.run_episode(scenario, scenario_seed)


def _validation_payload(validation: ScenarioValidation) -> dict[str, Any]:
    return {
        "potential_conflict": validation.potential_conflict,
        "solvable": validation.solvable,
        "invalid_geometry": validation.invalid_geometry,
        "clearly_unsolvable": validation.clearly_unsolvable,
        "available_response_steps": validation.available_response_steps,
        "available_response_time": validation.available_response_time,
        "neutral": asdict(validation.neutral),
        "direct_to_goal": (
            None if validation.direct_to_goal is None else asdict(validation.direct_to_goal)
        ),
        "best_avoidance": asdict(validation.best_avoidance),
    }


def _sampled(config: dict[str, Any], scenario) -> SampledTrainingScenario:
    ownship = dict(config["ownship"])
    ownship.update(dict(scenario.ownship or {}))
    metadata = ScenarioMetadata(
        scenario_id=f"diagnostic_{scenario.scenario_seed}_{scenario.scenario_id}",
        scenario_family=scenario.scenario_id,
        encounter_type="MIXED_MULTI_TARGET_RISK",
        target_count=len(scenario.targets),
        maneuver_type=(
            "THREAT_HANDOFF"
            if scenario.scenario_id == "secondary_after_primary"
            else "RISK_RANKING_CHANGE"
        ),
        maneuver_direction=scenario.pattern.upper(),
        maneuver_is_dangerous=True,
        maneuver_trigger_step=scenario.maneuver_step,
        maneuver_trigger_time=(
            None
            if scenario.maneuver_step is None
            else scenario.maneuver_step
            * float(config["environment"]["integration_dt"])
            * int(config["environment"]["integration_substeps"])
        ),
        maneuver_magnitude=float(scenario.expected_risk_switch_count),
        initial_distance=float(
            np.linalg.norm(
                np.asarray(scenario.targets[0]["position"], dtype=np.float64)
                - np.asarray(ownship["start"], dtype=np.float64)
            )
        ),
        initial_relative_bearing=float(
            np.arctan2(
                scenario.targets[0]["position"][1] - ownship["start"][1],
                scenario.targets[0]["position"][0] - ownship["start"][0],
            )
        ),
        initial_relative_speed=0.0,
        scenario_difficulty="diagnostic",
        scenario_seed=scenario.scenario_seed,
        mirror=scenario.mirror,
        pattern=scenario.pattern,
        maneuver_trigger_steps=scenario.maneuver_steps,
        expected_risk_switch_count=scenario.expected_risk_switch_count,
        risk_handoff_interval_steps=scenario.risk_handoff_interval_steps,
    )
    current = tuple(
        float(value)
        for value in (scenario.environment_overrides or {}).get("current", (0.0, 0.0))
    )
    return SampledTrainingScenario(
        metadata=metadata,
        ownship=ownship,
        targets=scenario.targets,
        current=current,
        static_obstacles=(),
        max_steps=scenario.max_steps,
    )


def _finite_mean(values) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def _stratum(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {"episodes": 0}
    return {
        "episodes": count,
        "success_rate": _finite_mean(row["metrics"]["success"] for row in rows),
        "collision_rate": _finite_mean(row["metrics"]["collision"] for row in rows),
        "timeout_rate": _finite_mean(row["metrics"]["timeout"] for row in rows),
        "safety_domain_intrusion_rate": _finite_mean(
            row["metrics"]["safety_domain_intrusion_rate"] for row in rows
        ),
        "minimum_distance": _finite_mean(
            row["metrics"]["minimum_distance"] for row in rows
        ),
        "path_length": _finite_mean(row["metrics"]["path_length"] for row in rows),
        "navigation_time": _finite_mean(
            row["metrics"]["navigation_time"] for row in rows
        ),
        "cumulative_turn": _finite_mean(
            row["metrics"]["cumulative_turn"] for row in rows
        ),
        "cumulative_speed_change": _finite_mean(
            row["metrics"]["cumulative_speed_change"] for row in rows
        ),
        "first_action_response_time": _finite_mean(
            row["metrics"]["response_time"] for row in rows
        ),
        "effective_response_time": _finite_mean(
            row["metrics"]["effective_response_time"] for row in rows
        ),
        "risk_target_switch_count": _finite_mean(
            row["metrics"]["risk_target_switch_count"] for row in rows
        ),
        "action_switch_count": _finite_mean(
            row["metrics"]["action_switch_count"] for row in rows
        ),
        "action_oscillation_rate": _finite_mean(
            row["metrics"]["action_oscillation_rate"] for row in rows
        ),
        "post_maneuver_collision_rate": _finite_mean(
            row["metrics"]["post_maneuver_collision"] for row in rows
        ),
        "post_maneuver_minimum_distance": _finite_mean(
            row["metrics"]["post_maneuver_minimum_distance"] for row in rows
        ),
        "collision_target_counts": dict(
            Counter(
                row["metrics"]["collision_target_id"]
                for row in rows
                if row["metrics"]["collision_target_id"] is not None
            )
        ),
    }


def run_frozen_multitarget_diagnostics(
    checkpoint: str | Path,
    config: dict[str, Any],
    output_directory: str | Path,
    episodes_per_family: int = 300,
    validation_cache: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate unique seeded geometries without updating any learned state."""

    if episodes_per_family <= 0:
        raise ValueError("episodes_per_family must be positive")
    output = Path(output_directory)
    reports = output / "reports"
    steps_directory = output / "steps"
    reports.mkdir(parents=True, exist_ok=True)
    steps_directory.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {key: value for key, value in config.items() if key != "_config_path"},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    checkpoint_path = Path(checkpoint).resolve()
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    evaluator = ScenarioEvaluator(checkpoint, gate_config=config)
    environment_config = make_environment_config(evaluator.config)
    cached_validation: dict[tuple[str, int], dict[str, Any]] = {}
    if validation_cache is not None:
        cached_payload = json.loads(Path(validation_cache).read_text(encoding="utf-8"))
        cached_validation = {
            (str(row["family"]), int(row["scenario_seed"])): dict(row["validation"])
            for row in cached_payload["per_episode"]
        }
    seed_start = int(config["multitarget_gate"]["diagnostic_seed_start"])
    rows: list[dict[str, Any]] = []
    entries = []
    for family_index, family in enumerate(FAMILIES):
        for episode in range(episodes_per_family):
            scenario_seed = seed_start + family_index * episodes_per_family + episode
            scenario = randomize_multitarget_scenario(
                family, scenario_seed, config["multitarget_scenarios"]
            )
            entries.append(
                (family, episode, scenario_seed, scenario, _sampled(evaluator.config, scenario))
            )
    missing = [
        entry
        for entry in entries
        if (entry[0], entry[2]) not in cached_validation
    ]
    if missing:
        workers = max(1, int(config["scenario_audit"].get("workers", 1)))
        tasks = [(entry[4], entry[2] + 700000) for entry in missing]
        if workers == 1:
            results = [
                validate_training_scenario(environment_config, scenario, config, seed)
                for scenario, seed in tasks
            ]
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_initialize_worker,
                initargs=(environment_config, config),
            ) as executor:
                results = list(executor.map(_validate_worker, tasks, chunksize=4))
        for entry, (_, validation) in zip(missing, results):
            cached_validation[(entry[0], entry[2])] = _validation_payload(validation)
    step_streams = {
        family: (steps_directory / f"{family}_steps.jsonl").open(
            "w", encoding="utf-8"
        )
        for family in FAMILIES
    }
    evaluation_workers = min(
        len(entries),
        max(1, int(config["multitarget_gate"].get("diagnostic_workers", 1))),
    )
    evaluation_executor = (
        ProcessPoolExecutor(
            max_workers=evaluation_workers,
            initializer=_initialize_evaluation_worker,
            initargs=(str(checkpoint_path), config),
        )
        if evaluation_workers > 1
        else None
    )
    evaluation_tasks = [(entry[3], entry[2]) for entry in entries]
    evaluation_results = (
        evaluation_executor.map(_evaluate_worker, evaluation_tasks, chunksize=1)
        if evaluation_executor is not None
        else (
            evaluator.run_episode(scenario, scenario_seed)
            for scenario, scenario_seed in evaluation_tasks
        )
    )
    try:
        for entry, (metrics, trace) in zip(entries, evaluation_results):
            family, episode, scenario_seed, scenario, sampled = entry
            validation_payload = cached_validation[(family, scenario_seed)]
            visible_ids = [
                {
                    item["target_id"]
                    for item in step["targets"]
                    if item["target_mask"]
                }
                for step in trace["steps"]
            ]
            required_ids = {item["id"] for item in scenario.targets}
            secondary_visible_before_primary = True
            if family == "secondary_after_primary" and scenario.maneuver_step is not None:
                secondary_visible_before_primary = all(
                    "secondary" in ids
                    for ids in visible_ids[: scenario.maneuver_step + 1]
                )
            expected_handoff = (
                None
                if scenario.maneuver_step is None
                or scenario.risk_handoff_interval_steps is None
                else scenario.maneuver_step + scenario.risk_handoff_interval_steps
            )
            first_secondary = next(
                (
                    int(step["step"])
                    for step in trace["steps"]
                    if step["max_risk_target_id"] == "secondary"
                    and (expected_handoff is None or step["step"] >= expected_handoff)
                ),
                None,
            )
            row = {
                "family": family,
                "episode": episode,
                "scenario_seed": scenario_seed,
                "scenario_signature": {
                    "ownship": scenario.ownship,
                    "targets": list(scenario.targets),
                    "maneuver_steps": list(scenario.maneuver_steps),
                    "mirror": scenario.mirror,
                    "pattern": scenario.pattern,
                },
                "validation": validation_payload,
                "observation": {
                    "all_targets_ever_visible": required_ids.issubset(
                        set().union(*visible_ids) if visible_ids else set()
                    ),
                    "secondary_visible_before_primary_release": secondary_visible_before_primary,
                },
                "main_risk_switch_delay": (
                    None
                    if first_secondary is None or expected_handoff is None
                    else first_secondary - expected_handoff
                ),
                "metrics": asdict(metrics),
            }
            rows.append(row)
            for step in trace["steps"]:
                step_streams[family].write(
                    json.dumps(
                        {
                            "episode_seed": scenario_seed,
                            "scenario_seed": scenario_seed,
                            "family": family,
                            **step,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if evaluation_executor is not None:
            evaluation_executor.shutdown(wait=True, cancel_futures=True)
        for stream in step_streams.values():
            stream.close()

    family_reports: dict[str, Any] = {}
    for family in FAMILIES:
        subset = [row for row in rows if row["family"] == family]
        dangerous = [row for row in subset if row["validation"]["potential_conflict"]]
        solvable = [row for row in subset if row["validation"]["solvable"]]
        valid_solvable = [
            row
            for row in subset
            if row["validation"]["potential_conflict"]
            and row["validation"]["solvable"]
            and not row["validation"]["invalid_geometry"]
        ]
        family_reports[family] = {
            "all_generated": _stratum(subset),
            "valid_dangerous": _stratum(dangerous),
            "solvable": _stratum(solvable),
            "valid_and_solvable": _stratum(valid_solvable),
            "unique_scenario_signatures": len(
                {
                    json.dumps(row["scenario_signature"], sort_keys=True)
                    for row in subset
                }
            ),
            "observation_all_targets_rate": _finite_mean(
                row["observation"]["all_targets_ever_visible"] for row in subset
            ),
            "secondary_previsible_rate": _finite_mean(
                row["observation"]["secondary_visible_before_primary_release"]
                for row in subset
            ),
            "main_risk_switch_delay": _finite_mean(
                row["main_risk_switch_delay"]
                for row in subset
                if row["main_risk_switch_delay"] is not None
            ),
            "successful_threat_handoff_rate": (
                _finite_mean(
                    row["metrics"]["collision"] == 0.0
                    and row["metrics"]["risk_target_switch_count"] >= 1
                    for row in valid_solvable
                )
                if family == "secondary_after_primary"
                else float("nan")
            ),
            "unnecessary_action_switch_rate": _finite_mean(
                row["metrics"]["action_oscillation_rate"]
                for row in valid_solvable
                if row["scenario_signature"]["pattern"]
                in {"close_same_action", "ranking_no_action", "dominant"}
            ),
        }
    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": digest.hexdigest(),
        "git_commit": git_value(["rev-parse", "HEAD"]),
        "git_branch": git_value(["branch", "--show-current"]),
        "diagnostic_only": True,
        "validation_cache": (
            None if validation_cache is None else str(Path(validation_cache).resolve())
        ),
        "episodes_per_family": episodes_per_family,
        "diagnostic_workers": evaluation_workers,
        "families": family_reports,
        "per_episode": rows,
    }
    (reports / "frozen_multitarget_diagnostics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    fields = (
        "family",
        "episode",
        "scenario_seed",
        "potential_conflict",
        "solvable",
        "invalid_geometry",
        "success",
        "collision",
        "timeout",
        "minimum_distance",
        "response_time",
        "effective_response_time",
        "risk_target_switch_count",
        "action_switch_count",
        "action_oscillation_rate",
        "collision_target_id",
        "main_risk_switch_delay",
    )
    with (reports / "frozen_multitarget_episodes.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "family": row["family"],
                    "episode": row["episode"],
                    "scenario_seed": row["scenario_seed"],
                    "potential_conflict": row["validation"]["potential_conflict"],
                    "solvable": row["validation"]["solvable"],
                    "invalid_geometry": row["validation"]["invalid_geometry"],
                    **{
                        key: row["metrics"][key]
                        for key in fields
                        if key in row["metrics"]
                    },
                    "main_risk_switch_delay": row["main_risk_switch_delay"],
                }
            )
    return result
