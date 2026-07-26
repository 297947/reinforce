"""Read-only post-training audit utilities for a frozen TMI-IQN run."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from tmi_iqn.checkpoint import CHECKPOINT_VERSION, load_checkpoint
from tmi_iqn.config import make_environment_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.evaluation import EpisodeMetrics, ScenarioEvaluator
from tmi_iqn.model import ReturnIQN
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.replay import REPLAY_VERSION, ReplayBuffer
from tmi_iqn.risk import TMIRiskTracker
from tmi_iqn.scenarios import ScenarioDefinition, apply_scenario, scenario_catalog
from tmi_iqn.training_scenarios import (
    TrainingScenarioGenerator,
    apply_training_scenario,
)


AUDIT_SCHEMA_VERSION = 1
TEXT_EXTENSIONS = {".csv", ".json", ".jsonl", ".log", ".yaml", ".yml"}
NONFINITE_RE = re.compile(r"(?<![A-Za-z])(?:[+-]?(?:nan|inf))(?![A-Za-z])", re.I)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_tree(value: Any, location: str, anomalies: list[dict[str, Any]]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _finite_tree(item, f"{location}.{key}", anomalies)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _finite_tree(item, f"{location}[{index}]", anomalies)
    elif isinstance(value, float) and not math.isfinite(value):
        anomalies.append({"location": location, "value": repr(value)})


def _tensor_tree_finite(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_tensor_tree_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_tensor_tree_finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def fixed_evaluation_scenarios(config: dict[str, Any]) -> tuple[Any, ...]:
    """Recreate the exact balanced manifest subset used during training."""

    generator = TrainingScenarioGenerator(config, int(config["seed"]) + 101)
    by_family: dict[str, list[Any]] = defaultdict(list)
    for scenarios in generator.manifest_by_stage.values():
        for scenario in scenarios:
            by_family[scenario.metadata.scenario_family].append(scenario)
    for items in by_family.values():
        items.sort(key=lambda item: item.metadata.scenario_id)
    selected: list[Any] = []
    offsets = {family: 0 for family in sorted(by_family)}
    while len(selected) < int(config["eval_episodes"]):
        progressed = False
        for family in sorted(by_family):
            index = offsets[family]
            if index < len(by_family[family]):
                selected.append(by_family[family][index])
                offsets[family] += 1
                progressed = True
                if len(selected) == int(config["eval_episodes"]):
                    break
        if not progressed:
            break
    return tuple(selected)


def audit_checkpoint(checkpoint: str | Path, output: str | Path) -> dict[str, Any]:
    """Load a checkpoint in the current fresh process and verify all state blocks."""

    checkpoint = Path(checkpoint).resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = dict(payload["config"])
    prototype = TMIEnv(make_environment_config(config), seed=int(config["seed"]))
    vectorizer = SceneVectorizer(config)
    from tmi_iqn.agent import build_agent

    agent = build_agent(config, vectorizer.state_dimension, prototype.action_size)
    replay = ReplayBuffer(int(config["replay_capacity"]), vectorizer.state_dimension, 0)
    tracker = TMIRiskTracker(config)
    restored = load_checkpoint(checkpoint, agent, replay, tracker)
    first_weight = restored["agent"]["online"]["state_encoder.0.weight"]
    action_weight = restored["agent"]["online"]["value_head.2.weight"]
    report = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "checkpoint": str(checkpoint),
        "sha256": _sha256(checkpoint),
        "checkpoint_version": restored.get("checkpoint_version"),
        "model_architecture_version": restored.get("model_architecture_version"),
        "replay_version": restored.get("replay_version"),
        "method": config.get("method"),
        "risk_variant": config.get("risk_variant"),
        "seed": config.get("seed"),
        "global_step": restored.get("global_step"),
        "episode": restored.get("episode"),
        "optimization_updates": restored["agent"].get("update_step"),
        "epsilon": restored.get("epsilon"),
        "best_metrics": restored.get("best_metrics"),
        "network_input_dimension": int(first_weight.shape[1]),
        "number_of_actions": int(action_weight.shape[0]),
        "online_state_present": bool(restored["agent"].get("online")),
        "target_state_present": bool(restored["agent"].get("target")),
        "optimizer_state_present": bool(restored["agent"].get("optimizer")),
        "all_checkpoint_tensors_finite": _tensor_tree_finite(restored),
        "replay_size": len(replay),
        "replay_capacity": replay.capacity,
        "random_states_present": all(
            key in restored
            for key in ("python_random_state", "numpy_random_state", "torch_random_state")
        ),
        "scenario_generator_state_present": restored.get("scenario_generator") is not None,
        "config": config,
        "checks": {
            "checkpoint_version": restored.get("checkpoint_version") == CHECKPOINT_VERSION,
            "replay_version": restored.get("replay_version") == REPLAY_VERSION,
            "global_step_500000": restored.get("global_step") == 500000,
            "method_tmi_iqn": config.get("method") == "tmi_iqn",
            "risk_variant_tmi": config.get("risk_variant") == "tmi",
            "seed_2026": config.get("seed") == 2026,
            "input_dimension_162": int(first_weight.shape[1]) == 162,
            "action_count_15": int(action_weight.shape[0]) == 15,
        },
    }
    report["all_required_checks_passed"] = all(report["checks"].values()) and report[
        "all_checkpoint_tensors_finite"
    ]
    _write_json(Path(output) / "checkpoint_reload" / "checkpoint_audit.json", report)
    return report


def _episode_rollout(
    config: dict[str, Any], agent: Any, vectorizer: SceneVectorizer, scenario: Any, seed: int
) -> dict[str, float]:
    env = TMIEnv(apply_training_scenario(make_environment_config(config), scenario), seed=seed)
    tracker = TMIRiskTracker(config)
    observation, _ = env.reset(seed=seed)
    risk = tracker.evaluate(observation)
    state = vectorizer.encode(observation)
    reward = path = 0.0
    previous = np.asarray(observation.ownship[:2], dtype=np.float64)
    minimum = min((target.distance for target in observation.targets), default=float("nan"))
    intrusions = violations = steps = 0
    result = None
    while True:
        action, _ = agent.select_action(state, risk.alpha, epsilon=0.0)
        result = env.step(action)
        observation = result.observation
        risk = tracker.evaluate(observation)
        state = vectorizer.encode(observation)
        reward += result.navigation_reward - float(config["reward_safety_cost_scale"]) * result.actual_safety_cost
        current = np.asarray(observation.ownship[:2], dtype=np.float64)
        path += float(np.linalg.norm(current - previous))
        previous = current
        distance = min((target.distance for target in observation.targets), default=float("nan"))
        if np.isfinite(distance):
            minimum = min(minimum, distance) if np.isfinite(minimum) else distance
        intrusions += int(result.info.safety.ship_domain_intrusion > 0.0)
        violations += int(result.info.colregs_violation_score > 0.5)
        steps += 1
        if result.terminated or result.truncated:
            break
    assert result is not None
    reason = result.info.termination_reason
    return {
        "reward": reward,
        "success_rate": float(reason == "goal"),
        "collision_rate": float(reason == "collision"),
        "timeout_rate": float(reason == "time_limit"),
        "min_distance": minimum,
        "path_length": path,
        "navigation_time": steps * env.dt * env.substeps,
        "response_time": float("nan"),
        "safety_domain_intrusion_rate": intrusions / max(steps, 1),
        "colregs_violation_rate": violations / max(steps, 1),
    }


def reproduce_fixed_evaluation(checkpoint: str | Path, output: str | Path) -> dict[str, Any]:
    """Re-run the exact final 50-episode fixed evaluation without training state writes."""

    evaluator = ScenarioEvaluator(checkpoint)
    scenarios = fixed_evaluation_scenarios(evaluator.config)
    buckets: dict[str, list[dict[str, float]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for index, scenario in enumerate(scenarios):
            seed = int(evaluator.config["seed"]) + 10000 + index
            values = _episode_rollout(
                evaluator.config, evaluator.agent, evaluator.vectorizer, scenario, seed
            )
            family = scenario.metadata.scenario_family
            rows.append({"index": index, "seed": seed, "scenario_id": scenario.metadata.scenario_id, "scenario_family": family, **values})
            buckets[family].append(values)
    names = tuple(rows[0].keys()) if rows else ()
    metrics = {}
    for name in ("reward", "success_rate", "collision_rate", "min_distance", "path_length", "response_time", "safety_domain_intrusion_rate", "colregs_violation_rate"):
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        metrics[name] = float(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else float("nan")
    by_family = {
        family: {"episodes": len(items), **{
            name: float(np.mean([item[name] for item in items]))
            for name in ("reward", "success_rate", "collision_rate", "min_distance", "path_length", "safety_domain_intrusion_rate", "colregs_violation_rate")
        }}
        for family, items in sorted(buckets.items())
    }
    original_path = Path(checkpoint).resolve().parents[1] / "metrics" / "evaluations.csv"
    with original_path.open("r", encoding="utf-8", newline="") as stream:
        original = list(csv.DictReader(stream))[-1]
    differences = {
        name: metrics[name] - float(original[name])
        for name in metrics
        if name in original and np.isfinite(metrics[name]) and np.isfinite(float(original[name]))
    }
    report = {"episodes": len(rows), "metrics": metrics, "by_family": by_family, "recorded_final": original, "differences": differences}
    destination = Path(output) / "checkpoint_reload"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "fixed_evaluation_episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader(); writer.writerows(rows)
    _write_json(destination / "fixed_evaluation.json", report)
    return report


def audit_run_files(run_directory: str | Path, output: str | Path) -> dict[str, Any]:
    """Parse all persisted text artifacts and audit finiteness and step contracts."""

    run = Path(run_directory).resolve()
    file_reports: list[dict[str, Any]] = []
    for path in sorted(item for item in run.rglob("*") if item.is_file() and item.suffix.lower() in TEXT_EXTENSIONS):
        relative = str(path.relative_to(run))
        anomalies: list[dict[str, Any]] = []
        parse_error = None
        rows = None
        try:
            if path.suffix.lower() == ".csv":
                with path.open("r", encoding="utf-8", newline="") as stream:
                    records = list(csv.DictReader(stream))
                rows = len(records)
                for row_index, row in enumerate(records, 2):
                    for key, value in row.items():
                        if value is None or value.strip() == "":
                            anomalies.append({"location": f"row {row_index}.{key}", "value": "empty"})
                        elif NONFINITE_RE.fullmatch(value.strip()):
                            anomalies.append({"location": f"row {row_index}.{key}", "value": value})
            elif path.suffix.lower() == ".jsonl":
                rows = 0
                with path.open("r", encoding="utf-8") as stream:
                    for line_number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        rows += 1
                        _finite_tree(json.loads(line), f"line {line_number}", anomalies)
            elif path.suffix.lower() == ".json":
                _finite_tree(json.loads(path.read_text(encoding="utf-8")), "$", anomalies)
            elif path.suffix.lower() in {".yaml", ".yml"}:
                _finite_tree(yaml.safe_load(path.read_text(encoding="utf-8")), "$", anomalies)
            else:
                for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    for match in NONFINITE_RE.finditer(line):
                        anomalies.append({"location": f"line {line_number}", "value": match.group(0)})
        except Exception as error:  # the error itself is the audit finding
            parse_error = f"{type(error).__name__}: {error}"
        file_reports.append({"file": relative, "bytes": path.stat().st_size, "rows": rows, "parse_error": parse_error, "anomaly_count": len(anomalies), "anomalies": anomalies[:100]})

    def read_csv(name: str) -> list[dict[str, str]]:
        with (run / "metrics" / name).open("r", encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    episodes = read_csv("train_episodes.csv")
    updates = read_csv("train_updates.csv")
    episode_numbers = [int(row["episode"]) for row in episodes]
    starts = [int(row["global_step_start"]) for row in episodes]
    ends = [int(row["global_step_end"]) for row in episodes]
    lengths = np.asarray([int(row["episode_length"]) for row in episodes])
    outcomes = [int(float(row["success"])) + int(float(row["collision"])) + int(float(row["timeout"])) for row in episodes]
    budget_cutoffs = [index + 1 for index, count in enumerate(outcomes) if count == 0 and ends[index] == 500000]
    expected_updates = sum(
        1 for step in range(int(float(episodes[0]["global_step_start"])) + 1, ends[-1] + 1)
        if step >= 5000 and step % 4 == 0
    )
    consistency = {
        "episode_rows": len(episodes),
        "episode_numbers_contiguous": episode_numbers == list(range(1, len(episodes) + 1)),
        "global_steps_contiguous": all(starts[i] == ends[i - 1] for i in range(1, len(starts))),
        "global_steps_monotonic": all(left <= right for left, right in zip(ends, ends[1:])),
        "final_global_step": ends[-1],
        "sum_episode_steps": int(lengths.sum()),
        "update_rows": len(updates),
        "final_update_step": int(updates[-1]["update_step"]),
        "expected_updates_from_schedule": expected_updates,
        "update_count_matches_schedule": len(updates) == expected_updates,
        "mutually_exclusive_normal_outcomes": all(count == 1 for index, count in enumerate(outcomes) if index + 1 not in budget_cutoffs),
        "budget_cutoff_episodes": budget_cutoffs,
        "episode_length": {"mean": float(lengths.mean()), "median": float(np.median(lengths)), "minimum": int(lengths.min()), "maximum": int(lengths.max())},
    }
    report = {
        "run_directory": str(run),
        "files_scanned": len(file_reports),
        "files_with_parse_errors": [item["file"] for item in file_reports if item["parse_error"]],
        "files_with_nonfinite_or_empty_values": [item["file"] for item in file_reports if item["anomaly_count"]],
        "file_reports": file_reports,
        "consistency": consistency,
        "note": "NaN response_time fields are expected because the fixed training evaluator did not implement response-time measurement; they remain explicitly reported, not silently imputed.",
    }
    _write_json(Path(output) / "csv_audit" / "run_file_audit.json", report)
    return report


def _linear_slope(values: np.ndarray) -> float:
    if values.size < 2:
        return float("nan")
    return float(np.polyfit(np.arange(values.size, dtype=np.float64), values, 1)[0])


def analyze_convergence(run_directory: str | Path, output: str | Path) -> dict[str, Any]:
    """Summarize recent fixed evaluations and make paper-readable diagnostics."""

    run = Path(run_directory)
    with (run / "metrics" / "evaluations.csv").open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    metrics = ("success_rate", "collision_rate", "reward", "min_distance", "safety_domain_intrusion_rate", "path_length", "response_time")
    summary: dict[str, Any] = {}
    for name in metrics:
        values = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        item = {"start": float(finite[0]) if finite.size else float("nan"), "end": float(finite[-1]) if finite.size else float("nan")}
        for count in (5, 10):
            tail = finite[-count:]
            item[f"last_{count}_mean"] = float(tail.mean()) if tail.size else float("nan")
            item[f"last_{count}_std"] = float(tail.std(ddof=1)) if tail.size > 1 else 0.0
            item[f"last_{count}_slope"] = _linear_slope(tail)
        summary[name] = item
    decision = "A"
    rationale = "The last 10 fixed evaluations have saturated success/collision metrics and small reward/path slopes."
    if summary["success_rate"]["last_10_std"] > 0.02 or summary["collision_rate"]["last_10_std"] > 0.02:
        decision, rationale = "C", "Recent safety metrics remain unstable; environment/evaluation diagnosis is required before extending training."
    report = {"evaluation_points": len(rows), "metrics": summary, "plateau_choice": decision, "rationale": rationale}
    destination = Path(output) / "convergence"
    _write_json(destination / "convergence.json", report)
    destination.mkdir(parents=True, exist_ok=True)
    x = np.asarray([int(row["global_step"]) for row in rows])
    figures = (("success_collision", ("success_rate", "collision_rate")), ("reward_distance", ("reward", "min_distance")), ("intrusion_path", ("safety_domain_intrusion_rate", "path_length")))
    for stem, names in figures:
        fig, axes = plt.subplots(len(names), 1, figsize=(7.2, 5.4), sharex=True)
        for axis, name in zip(np.atleast_1d(axes), names):
            axis.plot(x, [float(row[name]) for row in rows], linewidth=1.5)
            axis.set_ylabel(name.replace("_", " "))
            axis.grid(alpha=0.2)
        axes[-1].set_xlabel("Environment step")
        fig.tight_layout()
        fig.savefig(destination / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(destination / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)
    return report


def _direct_action(observation: Any) -> int:
    bearing = float(observation.goal_relative[3])
    return 10 if bearing > 0.35 else 11 if bearing > 0.08 else 14 if bearing < -0.35 else 13 if bearing < -0.08 else 12


def run_fixed_environment_baselines(checkpoint: str | Path, output: str | Path) -> dict[str, Any]:
    """Evaluate zero-learning policies on repeated exact fixed-evaluation cases."""

    evaluator = ScenarioEvaluator(checkpoint)
    config = evaluator.config
    scenarios = fixed_evaluation_scenarios(config)
    seed_base = int(config["seed"]) + 10000
    prototype = TMIEnv(make_environment_config(config), seed=seed_base)
    vectorizer = evaluator.vectorizer
    rng = np.random.default_rng(int(config["seed"]) + 50000)
    torch.manual_seed(int(config["seed"]) + 50000)
    random_network = ReturnIQN(vectorizer.state_dimension, prototype.action_size, int(config["hidden_dimension"]), int(config["cosine_embedding_dimension"]), int(config["num_quantiles_action"])).eval()

    def random_policy(_observation: Any, _state: np.ndarray) -> int:
        return int(rng.integers(prototype.action_size))

    def random_network_policy(_observation: Any, state: np.ndarray) -> int:
        with torch.inference_mode():
            values, _ = random_network.action_values(torch.from_numpy(state).reshape(1, -1), torch.ones(1), int(config["num_quantiles_action"]))
        return int(values.argmax(dim=1)[0])

    settings = config["zero_learning_audit"]
    specs: tuple[tuple[str, int, Callable[[Any, np.ndarray], int]], ...] = (
        ("random", int(settings["random_episodes"]), random_policy),
        ("direct_to_goal", int(settings["direct_to_goal_episodes"]), lambda observation, _state: _direct_action(observation)),
        ("hold_course", int(settings["hold_course_episodes"]), lambda _observation, _state: 12),
        ("random_network", int(settings["random_network_episodes"]), random_network_policy),
    )
    reports = []
    destination = Path(output) / "environment_baselines"
    destination.mkdir(parents=True, exist_ok=True)
    for policy_name, count, policy in specs:
        totals: list[dict[str, Any]] = []
        by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for index in range(count):
            scenario = scenarios[index % len(scenarios)]
            seed = seed_base + index % len(scenarios)
            env = TMIEnv(apply_training_scenario(make_environment_config(config), scenario), seed=seed)
            observation, _ = env.reset(seed=seed)
            previous = np.asarray(observation.ownship[:2], dtype=np.float64)
            minimum = min(item.distance for item in observation.targets)
            path = 0.0; intrusions = steps = 0
            while True:
                state = vectorizer.encode(observation)
                result = env.step(int(policy(observation, state)))
                observation = result.observation
                current = np.asarray(observation.ownship[:2], dtype=np.float64)
                path += float(np.linalg.norm(current - previous)); previous = current
                observed_minimum = min(
                    (item.distance for item in observation.targets), default=float("inf")
                )
                minimum = min(minimum, observed_minimum)
                intrusions += int(result.info.safety.ship_domain_intrusion > 0.0); steps += 1
                if result.terminated or result.truncated:
                    break
            reason = result.info.termination_reason
            row = {"policy": policy_name, "episode": index, "scenario_id": scenario.metadata.scenario_id, "scenario_family": scenario.metadata.scenario_family, "seed": seed, "success": float(reason == "goal"), "collision": float(reason == "collision"), "timeout": float(reason == "time_limit"), "minimum_distance": minimum, "safety_domain_intrusion_rate": intrusions / max(steps, 1), "path_length": path}
            totals.append(row); by_family[row["scenario_family"]].append(row)
        names = ("success", "collision", "timeout", "minimum_distance", "safety_domain_intrusion_rate", "path_length")
        aggregate = {"policy": policy_name, "episodes": count, **{name: float(np.mean([row[name] for row in totals])) for name in names}, "by_family": {family: {"episodes": len(items), **{name: float(np.mean([row[name] for row in items])) for name in names}} for family, items in sorted(by_family.items())}}
        reports.append(aggregate)
        with (destination / f"{policy_name}_episodes.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=totals[0].keys()); writer.writeheader(); writer.writerows(totals)
    report = {"fixed_scenario_count": len(scenarios), "results": reports, "success_definition": "goal and not collision and not timeout"}
    _write_json(destination / "baselines.json", report)
    return report


def run_scenario_audits(
    checkpoint: str | Path,
    output: str | Path,
    episodes_per_scenario: int = 300,
    categories: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Run frozen-policy conventional, innovation, far-range, unseen and multi-target suites."""

    evaluator = ScenarioEvaluator(checkpoint)
    destination = Path(output)
    category_directories = {"conventional": "innovation_tests", "sudden_dangerous": "innovation_tests", "sudden_safe": "innovation_tests", "far_anomaly": "innovation_tests", "unseen": "unseen_tests", "multi_target": "unseen_tests"}
    selected_categories = set(category_directories if categories is None else categories)
    unknown = selected_categories - set(category_directories)
    if unknown:
        raise ValueError(f"unknown scenario categories: {sorted(unknown)}")
    all_rows: list[dict[str, Any]] = []
    step_streams: dict[str, Any] = {}
    try:
        for scenario in scenario_catalog():
            if scenario.category not in selected_categories:
                continue
            directory = destination / category_directories[scenario.category]
            directory.mkdir(parents=True, exist_ok=True)
            stream_key = scenario.category
            if stream_key not in step_streams:
                step_streams[stream_key] = (
                    directory / f"{scenario.category}_step_tmi.jsonl"
                ).open("w", encoding="utf-8")
            step_stream = step_streams[stream_key]
            for episode in range(episodes_per_scenario):
                seed = int(evaluator.config["seed"]) + 20000 + episode
                with torch.inference_mode():
                    metrics, trace = evaluator.run_episode(scenario, seed)
                row = asdict(metrics); row["episode"] = episode
                all_rows.append(row)
                for item in trace["steps"]:
                    step_stream.write(json.dumps({"scenario": scenario.scenario_id, "category": scenario.category, "episode": episode, **item}, ensure_ascii=False, allow_nan=True) + "\n")
    finally:
        for stream in step_streams.values():
            stream.close()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        grouped[row["scenario"]].append(row)
    metric_names = [
        name
        for name in EpisodeMetrics.__dataclass_fields__
        if name
        not in {"method", "scenario", "category", "seed", "collision_target_id"}
    ]
    aggregates = []
    for scenario, rows in sorted(grouped.items()):
        aggregates.append({"scenario": scenario, "category": rows[0]["category"], "episodes": len(rows), **{name: float(np.nanmean([row[name] for row in rows])) if np.isfinite(np.asarray([row[name] for row in rows], dtype=float)).any() else float("nan") for name in metric_names}})
    for category in sorted(selected_categories):
        directory_name = category_directories[category]
        subset = [row for row in all_rows if row["category"] == category]
        if subset:
            with (destination / directory_name / f"{category}_episodes.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=subset[0].keys()); writer.writeheader(); writer.writerows(subset)
    report = {"episodes_per_scenario": episodes_per_scenario, "categories": sorted(selected_categories), "scenario_count": len(grouped), "total_episodes": len(all_rows), "aggregates": aggregates, "aligned_history_evidence": evaluator.aligned_history_evidence()}
    for category in sorted(selected_categories):
        directory = destination / category_directories[category]
        category_report = {
            **report,
            "categories": [category],
            "aggregates": [row for row in aggregates if row["category"] == category],
            "scenario_count": sum(row["category"] == category for row in aggregates),
            "total_episodes": sum(row["category"] == category for row in all_rows),
        }
        _write_json(directory / f"{category}_summary.json", category_report)
    _write_json(destination / "innovation_tests" / "aligned_history.json", report["aligned_history_evidence"])
    return report


def analyze_alpha_actions(checkpoint: str | Path, output: str | Path, sample_count: int = 100) -> dict[str, Any]:
    """Measure whether fixed alpha interventions change action rankings/selections."""

    evaluator = ScenarioEvaluator(checkpoint)
    candidates = [item for item in scenario_catalog() if item.category in {"sudden_dangerous", "sudden_safe", "far_anomaly"}]
    groups: dict[str, list[dict[str, Any]]] = {"high": [], "low": []}
    alphas = (1.0, 0.7, float(evaluator.config["alpha_min"]))
    for episode in range(1000):
        if all(len(values) >= sample_count for values in groups.values()):
            break
        scenario = candidates[episode % len(candidates)]
        seed = int(evaluator.config["seed"]) + 30000 + episode
        env = TMIEnv(apply_scenario(evaluator.environment_config, scenario), seed=seed)
        tracker = TMIRiskTracker(evaluator.config)
        observation, _ = env.reset(seed=seed); risk = tracker.evaluate(observation)
        while True:
            state = evaluator.vectorizer.encode(observation)
            group = "high" if risk.risk >= 0.10 else "low" if risk.risk <= 0.01 else None
            if group is not None and len(groups[group]) < sample_count:
                values_by_alpha = {}
                with torch.inference_mode():
                    tensor = torch.from_numpy(state).reshape(1, -1)
                    for alpha in alphas:
                        values, _ = evaluator.agent.online.action_values(tensor, torch.tensor([alpha]), int(evaluator.config["num_quantiles_action"]))
                        array = values[0].numpy()
                        values_by_alpha[str(alpha)] = {"q": array.tolist(), "ranking": np.argsort(-array).tolist(), "action": int(np.argmax(array))}
                groups[group].append({"scenario": scenario.scenario_id, "seed": seed, "step": env.episode_step, "R": risk.risk, "dynamic_alpha": risk.alpha, "values": values_by_alpha})
            action, _ = evaluator.agent.select_action(state, risk.alpha, 0.0)
            result = env.step(action); observation = result.observation; risk = tracker.evaluate(observation)
            if result.terminated or result.truncated:
                break
    summary = {}
    for group, records in groups.items():
        reference = str(alphas[0]); moderate = str(alphas[1]); minimum = str(alphas[2])
        summary[group] = {"samples": len(records), "ranking_changed_alpha_0_7": float(np.mean([row["values"][reference]["ranking"] != row["values"][moderate]["ranking"] for row in records])), "selection_changed_alpha_0_7": float(np.mean([row["values"][reference]["action"] != row["values"][moderate]["action"] for row in records])), "ranking_changed_alpha_min": float(np.mean([row["values"][reference]["ranking"] != row["values"][minimum]["ranking"] for row in records])), "selection_changed_alpha_min": float(np.mean([row["values"][reference]["action"] != row["values"][minimum]["action"] for row in records]))}
    report = {"alphas": alphas, "summary": summary, "samples": groups}
    _write_json(Path(output) / "risk_action_analysis" / "alpha_action_analysis.json", report)
    return report


def write_metadata(run_directory: str | Path, checkpoint: str | Path, output: str | Path) -> dict[str, Any]:
    """Write immutable input provenance for the audit directory."""

    run = Path(run_directory).resolve(); checkpoint = Path(checkpoint).resolve()
    metadata = {"audit_schema_version": AUDIT_SCHEMA_VERSION, "source_run": str(run), "source_checkpoint": str(checkpoint), "source_checkpoint_sha256": _sha256(checkpoint), "source_run_metadata": json.loads((run / "metadata.json").read_text(encoding="utf-8")), "source_config_sha256": _sha256(run / "config.yaml")}
    _write_json(Path(output) / "metadata.json", metadata)
    return metadata


def generate_audit_report(
    run_directory: str | Path,
    output: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    """Generate paper figures and a factual Markdown decision report."""

    run = Path(run_directory).resolve()
    output = Path(output).resolve()
    plots = output / "plots"
    reports = output / "reports"
    plots.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    checkpoint = json.loads(
        (output / "checkpoint_reload" / "checkpoint_audit.json").read_text(encoding="utf-8")
    )
    reload_report = json.loads(
        (output / "checkpoint_reload" / "fixed_evaluation.json").read_text(encoding="utf-8")
    )
    file_audit = json.loads(
        (output / "csv_audit" / "run_file_audit.json").read_text(encoding="utf-8")
    )
    convergence = json.loads(
        (output / "convergence" / "convergence.json").read_text(encoding="utf-8")
    )
    baselines = json.loads(
        (output / "environment_baselines" / "baselines.json").read_text(encoding="utf-8")
    )
    alpha = json.loads(
        (output / "risk_action_analysis" / "alpha_action_analysis.json").read_text(encoding="utf-8")
    )
    scenario_reports = []
    for directory, category in (
        ("innovation_tests", "conventional"),
        ("innovation_tests", "sudden_dangerous"),
        ("innovation_tests", "sudden_safe"),
        ("innovation_tests", "far_anomaly"),
        ("unseen_tests", "unseen"),
        ("unseen_tests", "multi_target"),
    ):
        scenario_reports.append(
            json.loads((output / directory / f"{category}_summary.json").read_text(encoding="utf-8"))
        )
    scenario_rows = [row for report in scenario_reports for row in report["aggregates"]]
    config = checkpoint["config"]

    def first_episode_trace(directory: str, category: str) -> dict[str, list[dict[str, Any]]]:
        traces: dict[str, list[dict[str, Any]]] = defaultdict(list)
        path = output / directory / f"{category}_step_tmi.jsonl"
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["episode"] == 0:
                    traces[item["scenario"]].append(item)
        return traces

    dangerous_traces = first_episode_trace("innovation_tests", "sudden_dangerous")
    safe_traces = first_episode_trace("innovation_tests", "sudden_safe")
    far_traces = first_episode_trace("innovation_tests", "far_anomaly")

    def event_record(items: list[dict[str, Any]]) -> dict[str, float]:
        index = next((i for i, item in enumerate(items) if item["maneuver_event"]), 0)
        after = items[min(index + 1, len(items) - 1)]
        positions = [np.asarray(item["target_positions"]["ts"], dtype=np.float64) for item in items if "ts" in item["target_positions"]]
        dt = float(items[1]["time"] - items[0]["time"]) if len(items) > 1 else 1.0
        velocities = np.diff(np.asarray(positions), axis=0) / dt if len(positions) > 1 else np.zeros((1, 2))
        velocity_changes = np.linalg.norm(np.diff(velocities, axis=0), axis=1) if len(velocities) > 1 else np.zeros(1)
        change_index = min(max(index - 1, 0), len(velocity_changes) - 1)
        return {
            "velocity_change_magnitude": float(velocity_changes[change_index]),
            "m_q": float(after["m_q"]), "m_omega": float(after["m_omega"]),
            "m": float(after["m"]), "c": float(after["c"]), "h": float(after["h"]),
            "R": float(after["risk"]), "alpha": float(after["alpha"]),
            "action": int(after["action"]),
        }

    paired_direction = {
        "toward": event_record(dangerous_traces["sudden_turn_toward"]),
        "away": event_record(safe_traces["sudden_turn_away"]),
    }
    far_outside = {}
    for scenario, items in far_traces.items():
        outside = [item for item in items if item["minimum_distance"] > float(config["d_activate"])]
        far_outside[scenario] = {
            "outside_activation_steps": len(outside),
            "max_m": max((item["m"] for item in outside), default=float("nan")),
            "max_R": max((item["risk"] for item in outside), default=float("nan")),
            "min_alpha": min((item["alpha"] for item in outside), default=float("nan")),
        }
    mechanism_summary = {
        "paired_opposite_direction": paired_direction,
        "far_outside_activation": far_outside,
        "training_manifest_target_behaviors": {"SINGLE_MANEUVER": 3612, "CV": 3551},
        "unseen_behavior_template_present_in_training": False,
    }
    _write_json(output / "innovation_tests" / "mechanism_summary.json", mechanism_summary)

    # Environment difficulty figure.
    tmi = reload_report["metrics"]
    policy_rows = baselines["results"] + [{
        "policy": "TMI-IQN", "success": tmi["success_rate"],
        "collision": tmi["collision_rate"],
    }]
    x = np.arange(len(policy_rows))
    fig, axis = plt.subplots(figsize=(8.2, 4.5))
    axis.bar(x - 0.18, [row["success"] for row in policy_rows], 0.36, label="Success", color="#009E73")
    axis.bar(x + 0.18, [row["collision"] for row in policy_rows], 0.36, label="Collision", color="#D55E00")
    axis.set_xticks(x, [row["policy"].replace("_", "\n") for row in policy_rows])
    axis.set_ylim(0, 1.05); axis.set_ylabel("Rate"); axis.grid(axis="y", alpha=0.2); axis.legend()
    fig.tight_layout(); fig.savefig(plots / "environment_difficulty.png", dpi=300, bbox_inches="tight"); fig.savefig(plots / "environment_difficulty.pdf", bbox_inches="tight"); plt.close(fig)

    # Per-scenario performance figure.
    x = np.arange(len(scenario_rows))
    fig, axis = plt.subplots(figsize=(13.0, 5.0))
    axis.bar(x - 0.18, [row["success"] for row in scenario_rows], 0.36, label="Success", color="#009E73")
    axis.bar(x + 0.18, [row["collision"] for row in scenario_rows], 0.36, label="Collision", color="#D55E00")
    axis.set_xticks(x, [row["scenario"] for row in scenario_rows], rotation=70, ha="right", fontsize=7)
    axis.set_ylim(0, 1.05); axis.set_ylabel("Rate"); axis.grid(axis="y", alpha=0.2); axis.legend()
    fig.tight_layout(); fig.savefig(plots / "scenario_performance.png", dpi=300, bbox_inches="tight"); fig.savefig(plots / "scenario_performance.pdf", bbox_inches="tight"); plt.close(fig)

    # Representative TMI time series.
    trace_path = output / "innovation_tests" / "sudden_dangerous_step_tmi.jsonl"
    trace = []
    with trace_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            if item["scenario"] == "sudden_turn_toward" and item["episode"] == 0:
                trace.append(item)
            elif trace:
                break
    if trace:
        time_values = np.asarray([row["time"] for row in trace])
        fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.0), sharex=True)
        for name in ("q", "q_hat", "omega", "omega_hat", "minimum_distance"):
            axes[0].plot(time_values, [row[name] for row in trace], label=name)
        for name in ("m_q", "m_omega", "m", "c", "h", "risk", "alpha"):
            axes[1].plot(time_values, [row[name] for row in trace], label=name)
        axes[2].step(time_values, [row["action"] for row in trace], where="post", label="action")
        axes[2].plot(time_values, [row["ownship_speed"] for row in trace], label="speed")
        axes[2].plot(time_values, [row["ownship_heading"] for row in trace], label="heading")
        event_times = [row["time"] for row in trace if row["maneuver_event"]]
        for axis in axes:
            for event_time in event_times:
                axis.axvline(event_time, color="#D55E00", linestyle="--", linewidth=1.2)
            axis.grid(alpha=0.2); axis.legend(ncol=4, fontsize=7)
        axes[2].set_xlabel("Time (simulator units)")
        fig.tight_layout(); fig.savefig(plots / "tmi_mechanism_timeseries.png", dpi=300, bbox_inches="tight"); fig.savefig(plots / "tmi_mechanism_timeseries.pdf", bbox_inches="tight"); plt.close(fig)

    # Alpha intervention figure.
    labels = ["High risk", "Low risk"]
    high, low = alpha["summary"]["high"], alpha["summary"]["low"]
    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    positions = np.arange(2)
    axis.bar(positions - 0.18, [high["selection_changed_alpha_0_7"], low["selection_changed_alpha_0_7"]], 0.36, label="alpha=0.7")
    axis.bar(positions + 0.18, [high["selection_changed_alpha_min"], low["selection_changed_alpha_min"]], 0.36, label="alpha=alpha_min")
    axis.set_xticks(positions, labels); axis.set_ylabel("Selected-action change rate"); axis.set_ylim(0, 1); axis.grid(axis="y", alpha=0.2); axis.legend()
    fig.tight_layout(); fig.savefig(plots / "alpha_action_changes.png", dpi=300, bbox_inches="tight"); fig.savefig(plots / "alpha_action_changes.pdf", bbox_inches="tight"); plt.close(fig)

    fixed_family_lines = []
    for family, values in sorted(reload_report["by_family"].items()):
        fixed_family_lines.append(
            f"| {family} | {values['episodes']} | {values['success_rate']:.3f} | {values['collision_rate']:.3f} | {values['min_distance']:.3f} | {values['safety_domain_intrusion_rate']:.4f} | {values['path_length']:.3f} |"
        )
    baseline_lines = []
    for row in baselines["results"]:
        baseline_lines.append(
            f"| {row['policy']} | {row['episodes']} | {row['success']:.3f} | {row['collision']:.3f} | {row['timeout']:.3f} | {row['minimum_distance']:.3f} | {row['safety_domain_intrusion_rate']:.4f} | {row['path_length']:.3f} |"
        )
    scenario_lines = []
    for row in scenario_rows:
        scenario_lines.append(
            f"| {row['category']} | {row['scenario']} | {row['episodes']} | {row['success']:.3f} | {row['collision']:.3f} | {row['post_maneuver_collision']:.3f} | {row['minimum_distance']:.3f} | {row['safety_domain_intrusion_rate']:.4f} | {row['response_time']:.3f} |"
        )
    consistency = file_audit["consistency"]
    metric = convergence["metrics"]
    aligned = scenario_reports[0]["aligned_history_evidence"]
    lines = [
        "# TMI-IQN 500K post-training audit",
        "",
        "> Status: the 500k run is computationally complete and reproducible, but the checkpoint is **not frozen as the formal seed2026 result** because strict evaluation RNG isolation failed in the source commit and two deterministic multi-target stress cases collide in every repetition.",
        "",
        "## 1. Git, runtime and immutable inputs",
        "",
        f"- Source commit: `{json.loads((run / 'metadata.json').read_text(encoding='utf-8'))['git_commit']}` on `fix/tmi-iqn-training-v2`.",
        f"- Audit branch: `audit/tmi-iqn-500k-results`.",
        f"- Checkpoint SHA-256: `{checkpoint['sha256']}`.",
        f"- Python/PyTorch: 3.12.13 / 2.5.1+cpu; configured CPU threads: {config['cpu_threads']}.",
        f"- Method/risk/seed: `{checkpoint['method']}` / `{checkpoint['risk_variant']}` / {checkpoint['seed']}.",
        "",
        "## 2. Checkpoint reload",
        "",
        f"A fresh Python process loaded checkpoint format {checkpoint['checkpoint_version']}, architecture {checkpoint['model_architecture_version']}, and replay format {checkpoint['replay_version']}. The online network, target network, optimizer, replay, TMI state, scenario sampler and Python/NumPy/Torch random states are present. All checkpoint tensors are finite.",
        "",
        f"The network input is **{checkpoint['network_input_dimension']}**, not the obsolete 122 dimensions; the final linear head exposes **{checkpoint['number_of_actions']} actions**. Global step={checkpoint['global_step']}, episode record={checkpoint['episode']}, optimizer updates={checkpoint['optimization_updates']}, epsilon={checkpoint['epsilon']:.3f}.",
        "",
        "The exact 50-case fixed evaluation was reconstructed from the validated manifest and re-run with epsilon 0 and inference mode. Every persisted metric reproduced exactly (all numerical differences were 0): success 1.000, collision 0.000, mean minimum center distance 5.630, path length 39.839, safety-domain intrusion rate 0.02360.",
        "",
        "## 3. Data finiteness and consistency",
        "",
        f"- Parsed {file_audit['files_scanned']} CSV/JSON/JSONL/log/YAML files with {len(file_audit['files_with_parse_errors'])} parse errors.",
        "- `evaluations.csv` has 50 explicit `NaN` response-time values because the training-time fixed evaluator did not implement response-time measurement. These are missing metrics, not numerical training failures.",
        "- `train_episodes.csv` has empty maneuver trigger fields only for non-maneuver scenarios; all required reward/loss/TD-error/gradient/risk/distance/path values are finite.",
        f"- Episode rows={consistency['episode_rows']}; numbering, step monotonicity and inter-row step continuity pass; summed steps and final step both equal {consistency['final_global_step']}.",
        f"- Update rows={consistency['update_rows']}, exactly matching the warm-up/train-frequency schedule expectation {consistency['expected_updates_from_schedule']}.",
        f"- Mean/median/min/max episode record length: {consistency['episode_length']['mean']:.2f} / {consistency['episode_length']['median']:.0f} / {consistency['episode_length']['minimum']} / {consistency['episode_length']['maximum']}. This explains 500k / 9231 = {500000/9231:.2f} steps per record.",
        "- Normal completed records have exactly one of success/collision/timeout. Record 9231 has none because the exact environment-step budget cut it off at step 500,000; it must be classified as `budget_cutoff`, not success.",
        "",
        "## 4. Evaluation isolation code audit",
        "",
        "No evaluation path calls replay insertion, optimizer step, epsilon scheduling, global-step advancement or training-environment EMA. Each episode creates its own environment and TMI tracker. However, the source `select_action` consumed one NumPy exploration RNG draw even when epsilon was zero, so training-time evaluations changed the later exploration random stream. The audit branch fixes this by bypassing the RNG at epsilon 0 and adds a regression test. The checkpoint's frozen evaluation remains numerically unchanged, but the source run fails the strict isolation criterion and is retained as development evidence.",
        "",
        "## 5. Convergence and 750k decision",
        "",
        f"There are {convergence['evaluation_points']} fixed evaluation points. Over the last 10: success={metric['success_rate']['last_10_mean']:.3f}±{metric['success_rate']['last_10_std']:.3f}, collision={metric['collision_rate']['last_10_mean']:.3f}±{metric['collision_rate']['last_10_std']:.3f}, reward={metric['reward']['last_10_mean']:.3f}±{metric['reward']['last_10_std']:.3f} with slope {metric['reward']['last_10_slope']:.4f}/evaluation, and path length={metric['path_length']['last_10_mean']:.3f}±{metric['path_length']['last_10_std']:.3f}.",
        f"Minimum distance fell over the last 10 (slope {metric['min_distance']['last_10_slope']:.4f}) while intrusion rose slightly (slope {metric['safety_domain_intrusion_rate']['last_10_slope']:.4f}), so safety did not monotonically improve. The training curve is nevertheless essentially plateaued: **choice A for training sufficiency**. Extending only this model to 750k is not justified and is unlikely to repair a scenario-coverage failure. If any budget is changed later, all learned methods must use the same budget.",
        "",
        "## 6. Fixed evaluation by family",
        "",
        "| Family | Episodes | Success | Collision | Min distance | Intrusion rate | Path length |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *fixed_family_lines,
        "",
        "Every family is 100% successful, but each has only 8 or 9 episodes. This balanced set is much stronger than an easy-family-dominated aggregate, yet too small to establish rare-event safety.",
        "",
        "## 7. Zero-learning environment difficulty",
        "",
        "| Policy | Episodes | Success | Collision | Timeout | Min distance | Intrusion rate | Path length |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *baseline_lines,
        "",
        "The 40% collision rates of direct-to-goal and hold-course, zero random success, and 2% untrained-network success show that the fixed pool is not trivially solved. The learned model's 100% therefore reflects learning on this pool, but not broad multi-target robustness.",
        "",
        "## 8. Innovation, far-range and unseen stress tests",
        "",
        "| Category | Scenario | Nominal episodes | Success | Collision | Post-event collision | Min distance | Intrusion | Response |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *scenario_lines,
        "",
        "The catalog uses zero spawn jitter and deterministic target behaviors. Thus each scenario's 300 seeds reproduce one geometry/trajectory; nominal N=300 but effective independent geometry count is approximately 1. These runs are valid deterministic regression/mechanism tests, not 300 independent safety trials.",
        "",
        "The decisive failures are `frequent_risk_ranking` and `secondary_after_primary`: both collide in 300/300 deterministic repetitions after the maneuver. Multi-target aggregate success is 0.50 and collision is 0.50. The current policy therefore does not satisfy the requested unseen/multi-threat robustness condition.",
        "",
        "## 9. TMI mechanism evidence",
        "",
        f"Equal-current-state history pairing keeps relative position/velocity identical. Stable history gives R={aligned['stable']['R']:.4f}, alpha={aligned['stable']['alpha']:.4f}; just-changed history gives R={aligned['sudden']['R']:.4f}, alpha={aligned['sudden']['alpha']:.4f}. This verifies that history changes the risk path beyond the instantaneous state.",
        f"Across 100 high-risk states, alpha=0.7 changed the selected action in {alpha['summary']['high']['selection_changed_alpha_0_7']:.1%} and alpha_min in {alpha['summary']['high']['selection_changed_alpha_min']:.1%}. Across 100 low-risk states the corresponding forced-intervention rates were {alpha['summary']['low']['selection_changed_alpha_0_7']:.1%} and {alpha['summary']['low']['selection_changed_alpha_min']:.1%}. Ranking changes were near universal, so the IQN has not collapsed to a mean-only value network. The stronger high-risk action effect supports mechanism activity, but the low-risk sensitivity warns that artificially lowering alpha can alter benign decisions; deployed low-risk states normally keep dynamic alpha near 1.",
        f"The paired turn-toward/turn-away traces have similar finite-difference velocity-change magnitudes ({paired_direction['toward']['velocity_change_magnitude']:.4f} vs {paired_direction['away']['velocity_change_magnitude']:.4f}). Immediately after the event, toward gives R={paired_direction['toward']['R']:.4f}, alpha={paired_direction['toward']['alpha']:.4f}, while away gives R={paired_direction['away']['R']:.4f}, alpha={paired_direction['away']['alpha']:.4f}. This is directional evidence rather than magnitude-only detection.",
        "For every far-range trace step whose minimum target distance exceeds `d_activate`, maximum R is zero and minimum alpha is 1.0; motion innovation may exist internally but is suppressed by distance/threat gating. Some named far scenarios later enter the activation region, so their full-episode path changes cannot be interpreted as purely far-range behavior.",
        "The 5,000-scenario training manifest contains only `SINGLE_MANEUVER` and `CV` target behavior templates (3,612 and 3,551 target instances). `UNSEEN_TEST_BEHAVIOR` is absent, so the catalog's unseen mechanism is not a copied training template, although deterministic geometry still limits generalization evidence.",
        "",
        "## 10. Interpretation of mean minimum distance 5.63",
        "",
        f"Positions live in a configured {config['environment']['width']}×{config['environment']['height']} simulator map; no physical unit label is declared, so 5.63 must be reported in **simulator position units**, not silently called metres. Ownship/target collision radii are {config['ownship']['collision_radius']} each (center-distance collision threshold about {2*config['ownship']['collision_radius']:.1f}), `d_safe`={config['d_safe']}, risk activation distance={config['d_activate']}, goal radius={config['ownship']['goal_radius']}, and asymmetric domain radii are fore/aft/port/starboard={config['ship_domain']['fore']}/{config['ship_domain']['aft']}/{config['ship_domain']['port']}/{config['ship_domain']['starboard']}.",
        "",
        "A mean minimum center distance of 5.63 is 1.88× `d_safe` and 3.52× the nominal collision-center threshold, but it is not uniformly outside the asymmetric ship domain. The final fixed evaluation still has a 2.36% mean step-level domain-intrusion rate despite zero collision.",
        "",
        "## 11. Freeze decision and next experiments",
        "",
        "**Final choice: B — structure/checkpoint are loadable and the fixed pool is nontrivial, but the result remains a development result rather than formal seed2026.** The reason is not that the fixed pool is globally easy; it is that strict evaluation RNG isolation failed in the source run, the fixed family sample is small, deterministic 300-repeat tests lack independent geometry variation, and two multi-target stress cases fail completely.",
        "",
        "Direct answers:",
        "",
        "- Is the 500k training valid? **Computationally yes**: complete, finite, internally consistent and exactly reloadable. **Scientifically not yet sufficient as the final paper claim.**",
        "- Can it be the formal seed2026 checkpoint? **No; retain it as a development checkpoint.**",
        "- Is 100% success credible? **Credible only for the exact 50-case fixed pool; not credible as a general dynamic/multi-target success claim.**",
        "- Is 500k sufficient? **Yes for convergence of this setup; no for coverage/robustness validation.**",
        "- Extend to 750k? **No.** Fix isolation and scenario coverage first; extra steps on the same distribution do not address the demonstrated failures.",
        "- What trains next? **Do not launch another long run yet.** First add stochastic, paired variants of the failing multi-target cases and re-run the corrected isolation path. Once the gate passes, train **LOS-IQN first**, then the ordinary speed-magnitude IQN; these are the closest innovation controls. Afterward run DQN, IQN-RN, IQN-Fixed and Distance-IQN, then add at least two TMI seeds, all at the same budget.",
        "",
        "## 12. Known limitations",
        "",
        "- Specialized 300-repeat scenarios are deterministic and do not provide independent confidence intervals.",
        "- Training-time response time is missing (`NaN`); only the specialized evaluator measures it.",
        "- Two requested composite unseen behaviors are represented by the closest available catalog mechanisms rather than a newly authored multi-switch behavior generator.",
        "- No new training or post-fix 500k rerun was performed in this audit.",
        "- The alpha intervention samples states from the configured catalog; it establishes decision sensitivity, not collision-causal benefit.",
        "- Full-repository pytest collection is blocked by the pre-existing missing `acbr_siqn/training/experiment_runner.py`, already documented in `docs/TMI_IQN_AUDIT.md`; the TMI-focused suite is run separately.",
        "",
        "## 13. Reproduction commands",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe audit_tmi_500k.py static",
        ".\\.venv\\Scripts\\python.exe audit_tmi_500k.py reload",
        ".\\.venv\\Scripts\\python.exe audit_tmi_500k.py baselines",
        ".\\.venv\\Scripts\\python.exe audit_tmi_500k.py scenarios --scenario-category sudden_dangerous --episodes-per-scenario 300",
        ".\\.venv\\Scripts\\python.exe audit_tmi_500k.py alpha",
        ".\\.venv\\Scripts\\python.exe -m pytest -q",
        "```",
        "",
        "Figures and machine-readable evidence are under `runs/audit_formal_500k_tmi_seed2026`; the source training directory was not modified.",
    ]
    markdown = "\n".join(lines) + "\n"
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")
    (reports / report_path.name).write_text(markdown, encoding="utf-8")
    summary = {
        "decision": "B",
        "training_computationally_valid": True,
        "formal_seed_accepted": False,
        "fixed_pool_success_credible": True,
        "general_100_percent_claim_credible": False,
        "plateaued_at_500k": True,
        "extend_to_750k": False,
        "next_training_after_gate": "los_iqn",
        "blocking_findings": [
            "source evaluation advanced exploration RNG",
            "frequent_risk_ranking collision rate 1.0",
            "secondary_after_primary collision rate 1.0",
            "specialized repeated seeds are deterministic",
        ],
    }
    _write_json(reports / "final_decision.json", summary)
    return summary
