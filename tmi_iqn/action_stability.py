"""Read-only action-stability and threat-score diagnostics for frozen traces."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


@dataclass(frozen=True)
class StabilitySource:
    """One frozen checkpoint diagnostic directory and its training seed."""

    method: str
    training_seed: int
    directory: Path


def load_stability_config(path: str | Path) -> tuple[dict[str, Any], str]:
    """Load and validate the pre-registered stability-gate configuration."""

    source = Path(path).resolve()
    raw = source.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or int(config.get("schema_version", -1)) != 1:
        raise ValueError("action-stability config must have schema_version: 1")
    analysis = config.get("analysis", {})
    positive = (
        "collision_horizon_steps",
        "risk_action_coupling_window_steps",
        "risk_near_tie_absolute_margin",
        "q_near_tie_relative_margin",
        "command_zero_tolerance",
        "reliability_bins",
    )
    missing = [name for name in positive if name not in analysis]
    if missing:
        raise ValueError(f"action-stability config misses analysis keys: {missing}")
    if any(float(analysis[name]) <= 0.0 for name in positive):
        raise ValueError("all action-stability analysis thresholds must be positive")
    return config, hashlib.sha256(raw).hexdigest()


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def _auc(scores: Iterable[float], labels: Iterable[int]) -> float:
    values = np.asarray(list(scores), dtype=np.float64)
    targets = np.asarray(list(labels), dtype=np.int8)
    finite = np.isfinite(values)
    values, targets = values[finite], targets[finite]
    positives = int(np.sum(targets == 1))
    negatives = int(np.sum(targets == 0))
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    left = 0
    while left < values.size:
        right = left + 1
        while right < values.size and sorted_values[right] == sorted_values[left]:
            right += 1
        ranks[order[left:right]] = 0.5 * (left + 1 + right)
        left = right
    positive_rank_sum = float(np.sum(ranks[targets == 1]))
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def _reliability_bins(
    scores: list[float], labels: list[int], count: int
) -> list[dict[str, Any]]:
    bins: list[dict[str, Any]] = []
    for index in range(count):
        lower, upper = index / count, (index + 1) / count
        selected = [
            offset
            for offset, score in enumerate(scores)
            if math.isfinite(score)
            and score >= lower
            and (score < upper or (index == count - 1 and score <= upper))
        ]
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(selected),
                "mean_score": (
                    float(np.mean([scores[item] for item in selected]))
                    if selected
                    else float("nan")
                ),
                "future_collision_rate": (
                    float(np.mean([labels[item] for item in selected]))
                    if selected
                    else float("nan")
                ),
            }
        )
    return bins


def _episode_summary(
    rows: list[dict[str, Any]], analysis: dict[str, Any]
) -> dict[str, Any]:
    actions = [int(row["selected_action"]) for row in rows]
    headings = [float(row["applied_heading_command"]) for row in rows]
    speeds = [float(row["applied_speed_command"]) for row in rows]
    targets = [row.get("max_risk_target_id") for row in rows]
    action_switch = [False] + [left != right for left, right in zip(actions, actions[1:])]
    risk_switch = [False] + [
        left is not None and right is not None and left != right
        for left, right in zip(targets, targets[1:])
    ]
    tolerance = float(analysis["command_zero_tolerance"])
    reverse = [False] + [
        abs(left) > tolerance and abs(right) > tolerance and left * right < 0.0
        for left, right in zip(headings, headings[1:])
    ]
    speed_reverse = [False] + [
        abs(left) > tolerance and abs(right) > tolerance and left * right < 0.0
        for left, right in zip(speeds, speeds[1:])
    ]
    aba = [False] * min(2, len(actions)) + [
        actions[index] == actions[index - 2] != actions[index - 1]
        for index in range(2, len(actions))
    ]
    coupling = int(analysis["risk_action_coupling_window_steps"])
    coupled = 0
    for index, switched in enumerate(risk_switch):
        if switched and any(action_switch[index : index + coupling + 1]):
            coupled += 1
    full_tail_disagree: list[bool] = []
    selected_tail_match: list[bool] = []
    q_near_tie: list[bool] = []
    for row in rows:
        full = np.asarray(row["full_distribution_mean_q"], dtype=np.float64)
        tail = np.asarray(row["lower_tail_q"], dtype=np.float64)
        if full.shape != tail.shape or full.ndim != 1 or full.size < 2:
            raise ValueError("frozen trace has invalid action-value tensors")
        ordered = np.sort(tail)
        relative_gap = float((ordered[-1] - ordered[-2]) / max(abs(ordered[-1]), 1.0e-12))
        full_tail_disagree.append(int(np.argmax(full)) != int(np.argmax(tail)))
        selected_tail_match.append(int(row["selected_action"]) == int(np.argmax(tail)))
        q_near_tie.append(relative_gap <= float(analysis["q_near_tie_relative_margin"]))
    margins = [row.get("risk_margin_top1_top2") for row in rows]
    risk_near_tie = [
        value is not None
        and math.isfinite(float(value))
        and float(value) <= float(analysis["risk_near_tie_absolute_margin"])
        for value in margins
    ]
    terminal_collision = bool(rows[-1].get("collision", False))
    horizon = int(analysis["collision_horizon_steps"])
    future_collision = [
        int(terminal_collision and len(rows) - 1 - index < horizon)
        for index in range(len(rows))
    ]
    return {
        "steps": len(rows),
        "collision": terminal_collision,
        "action_switch": action_switch,
        "risk_switch": risk_switch,
        "reverse": reverse,
        "speed_reverse": speed_reverse,
        "aba": aba,
        "risk_switches": int(sum(risk_switch)),
        "coupled_risk_switches": coupled,
        "full_tail_disagree": full_tail_disagree,
        "selected_tail_match": selected_tail_match,
        "q_near_tie": q_near_tie,
        "risk_near_tie": risk_near_tie,
        "risk_scores": [float(row["risk"]) for row in rows],
        "intervention_scores": [1.0 - float(row["alpha"]) for row in rows],
        "future_collision": future_collision,
    }


def _aggregate(episodes: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    boolean_fields = (
        "action_switch",
        "risk_switch",
        "reverse",
        "speed_reverse",
        "aba",
        "full_tail_disagree",
        "selected_tail_match",
        "q_near_tie",
        "risk_near_tie",
    )
    counts = {name: sum(sum(item[name]) for item in episodes) for name in boolean_fields}
    steps = sum(item["steps"] for item in episodes)
    transitions = sum(max(item["steps"] - 1, 0) for item in episodes)
    aba_denominator = sum(max(item["steps"] - 2, 0) for item in episodes)
    risk_switches = sum(item["risk_switches"] for item in episodes)
    risk_scores = [value for item in episodes for value in item["risk_scores"]]
    intervention = [value for item in episodes for value in item["intervention_scores"]]
    labels = [value for item in episodes for value in item["future_collision"]]
    future_positive = int(sum(labels))
    future_reverse = sum(
        reverse and label
        for item in episodes
        for reverse, label in zip(item["reverse"], item["future_collision"])
    )
    future_action_switch = sum(
        switched and label
        for item in episodes
        for switched, label in zip(item["action_switch"], item["future_collision"])
    )
    nonfuture = steps - future_positive
    nonfuture_reverse = counts["reverse"] - future_reverse
    nonfuture_action_switch = counts["action_switch"] - future_action_switch
    future_reverse_rate = _safe_rate(future_reverse, future_positive)
    nonfuture_reverse_rate = _safe_rate(nonfuture_reverse, nonfuture)
    future_action_rate = _safe_rate(future_action_switch, future_positive)
    nonfuture_action_rate = _safe_rate(nonfuture_action_switch, nonfuture)
    return {
        "episodes": len(episodes),
        "collision_episodes": int(sum(item["collision"] for item in episodes)),
        "collision_rate": _safe_rate(
            int(sum(item["collision"] for item in episodes)), len(episodes)
        ),
        "steps": steps,
        "action_switch_rate": _safe_rate(counts["action_switch"], transitions),
        "reverse_switch_rate": _safe_rate(counts["reverse"], transitions),
        "speed_reverse_rate": _safe_rate(counts["speed_reverse"], transitions),
        "aba_oscillation_rate": _safe_rate(counts["aba"], aba_denominator),
        "risk_switch_rate": _safe_rate(counts["risk_switch"], transitions),
        "risk_switch_action_coupling_rate": _safe_rate(
            sum(item["coupled_risk_switches"] for item in episodes), risk_switches
        ),
        "risk_near_tie_rate": _safe_rate(counts["risk_near_tie"], steps),
        "q_near_tie_rate": _safe_rate(counts["q_near_tie"], steps),
        "full_mean_tail_disagreement_rate": _safe_rate(
            counts["full_tail_disagree"], steps
        ),
        "selected_action_tail_argmax_rate": _safe_rate(
            counts["selected_tail_match"], steps
        ),
        "future_collision_positive_steps": future_positive,
        "future_collision_negative_steps": steps - future_positive,
        "risk_future_collision_auc": _auc(risk_scores, labels),
        "intervention_future_collision_auc": _auc(intervention, labels),
        "future_collision_window_reverse_switch_rate": future_reverse_rate,
        "nonfuture_collision_window_reverse_switch_rate": nonfuture_reverse_rate,
        "future_minus_nonfuture_reverse_switch_rate": (
            future_reverse_rate - nonfuture_reverse_rate
        ),
        "future_collision_window_action_switch_rate": future_action_rate,
        "nonfuture_collision_window_action_switch_rate": nonfuture_action_rate,
        "future_minus_nonfuture_action_switch_rate": (
            future_action_rate - nonfuture_action_rate
        ),
        "risk_reliability_bins": _reliability_bins(risk_scores, labels, bins),
    }


def _load_valid_seeds(report_path: Path, family: str) -> set[int]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        int(row["scenario_seed"])
        for row in report["per_episode"]
        if row["family"] == family
        and bool(row["validation"]["potential_conflict"])
        and bool(row["validation"]["solvable"])
        and not bool(row["validation"]["invalid_geometry"])
    }


def analyze_source(source: StabilitySource, config: dict[str, Any]) -> dict[str, Any]:
    """Analyze all valid-and-solvable family traces for one checkpoint."""

    directory = source.directory.resolve()
    report_path = directory / "reports" / "frozen_multitarget_diagnostics.json"
    step_directory = directory / "steps"
    analysis = config["analysis"]
    families: dict[str, Any] = {}
    for step_path in sorted(step_directory.glob("*_steps.jsonl")):
        family = step_path.name.removesuffix("_steps.jsonl")
        valid_seeds = _load_valid_seeds(report_path, family)
        episodes: list[dict[str, Any]] = []
        current_seed: int | None = None
        current_rows: list[dict[str, Any]] = []
        with step_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                seed = int(row["scenario_seed"])
                if current_seed is not None and seed != current_seed:
                    if current_seed in valid_seeds:
                        episodes.append(_episode_summary(current_rows, analysis))
                    current_rows = []
                current_seed = seed
                current_rows.append(row)
        if current_seed is not None and current_seed in valid_seeds:
            episodes.append(_episode_summary(current_rows, analysis))
        families[family] = _aggregate(
            episodes, int(analysis["reliability_bins"])
        )
    return {
        "method": source.method,
        "training_seed": source.training_seed,
        "directory": str(directory),
        "families": families,
    }


def _required_metrics_finite(metrics: dict[str, Any]) -> bool:
    names = (
        "collision_rate",
        "action_switch_rate",
        "reverse_switch_rate",
        "speed_reverse_rate",
        "aba_oscillation_rate",
        "risk_switch_rate",
        "risk_near_tie_rate",
        "q_near_tie_rate",
        "full_mean_tail_disagreement_rate",
        "selected_action_tail_argmax_rate",
        "risk_future_collision_auc",
        "intervention_future_collision_auc",
        "future_collision_window_reverse_switch_rate",
        "nonfuture_collision_window_reverse_switch_rate",
        "future_minus_nonfuture_reverse_switch_rate",
        "future_collision_window_action_switch_rate",
        "nonfuture_collision_window_action_switch_rate",
        "future_minus_nonfuture_action_switch_rate",
    )
    return all(math.isfinite(float(metrics[name])) for name in names)


def analyze_stability_gate(
    sources: list[StabilitySource], config_path: str | Path
) -> dict[str, Any]:
    """Analyze sources and evaluate only data-integrity launch conditions."""

    config, digest = load_stability_config(config_path)
    results = [analyze_source(source, config) for source in sources]
    integrity = config["integrity_gate"]
    checks: dict[str, bool] = {}
    for result in results:
        for family, metrics in result["families"].items():
            prefix = f"{result['method']}.seed{result['training_seed']}.{family}"
            checks[f"{prefix}.episode_coverage"] = metrics["episodes"] >= int(
                integrity["minimum_valid_and_solvable_episodes_per_family"]
            )
            checks[f"{prefix}.step_coverage"] = metrics["steps"] >= int(
                integrity["minimum_logged_steps_per_family"]
            )
            if bool(integrity["require_both_collision_labels"]):
                checks[f"{prefix}.both_labels"] = bool(
                    metrics["future_collision_positive_steps"] > 0
                    and metrics["future_collision_negative_steps"] > 0
                )
            if bool(integrity["require_finite_metrics"]):
                checks[f"{prefix}.finite"] = _required_metrics_finite(metrics)
    aggregate, performance_checks, performance_evidence = _performance_gate(
        results, config["performance_gate"]
    )
    return {
        "schema_version": 1,
        "preregistration_config": str(Path(config_path).resolve()),
        "preregistration_sha256": digest,
        "preregistered_performance_gate": config["performance_gate"],
        "sources": results,
        "integrity_checks": checks,
        "additional_seed_training_authorized": bool(checks) and all(checks.values()),
        "aggregate_by_method": aggregate,
        "performance_evidence": performance_evidence,
        "performance_checks": performance_checks,
        "performance_gate_passed": bool(performance_checks)
        and all(performance_checks.values())
        and bool(checks)
        and all(checks.values()),
        "scope_note": (
            "Authorization is based only on trace integrity. Performance criteria "
            "remain frozen until all pre-registered training seeds are complete."
        ),
    }


def _mean_summary(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    count = int(array.size)
    mean = float(np.mean(array)) if count else float("nan")
    standard_deviation = float(np.std(array, ddof=1)) if count >= 2 else float("nan")
    critical_95 = {
        2: 12.706,
        3: 4.303,
        4: 3.182,
        5: 2.776,
        6: 2.571,
        7: 2.447,
        8: 2.365,
        9: 2.306,
        10: 2.262,
    }.get(count, 1.96)
    half_width = (
        critical_95 * standard_deviation / math.sqrt(count)
        if count >= 2
        else float("nan")
    )
    return {
        "count": count,
        "values": values,
        "mean": mean,
        "sample_standard_deviation": standard_deviation,
        "confidence_interval_95_t": [mean - half_width, mean + half_width],
    }


def _performance_gate(
    results: list[dict[str, Any]], gate: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, bool], dict[str, Any]]:
    required_seeds = {int(value) for value in gate["training_seeds"]}
    required_methods = [str(value) for value in gate["methods"]]
    metric_names = (
        "collision_rate",
        "reverse_switch_rate",
        "aba_oscillation_rate",
        "q_near_tie_rate",
        "risk_future_collision_auc",
        "future_minus_nonfuture_reverse_switch_rate",
    )
    aggregate: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    for method in required_methods:
        method_rows = [row for row in results if row["method"] == method]
        observed_seeds = {int(row["training_seed"]) for row in method_rows}
        checks[f"{method}.complete_training_seeds"] = (
            observed_seeds == required_seeds
            and len(method_rows) == len(required_seeds)
        )
        family_names = sorted(
            set.intersection(
                *(set(row["families"]) for row in method_rows)
            )
            if method_rows
            else set()
        )
        aggregate[method] = {
            "training_seeds": sorted(observed_seeds),
            "families": {},
        }
        for family in family_names:
            ordered = sorted(method_rows, key=lambda row: int(row["training_seed"]))
            aggregate[method]["families"][family] = {
                name: _mean_summary(
                    [float(row["families"][family][name]) for row in ordered]
                )
                for name in metric_names
            }
    evidence: dict[str, Any] = {}
    comparison_methods_present = all(
        method in aggregate and aggregate[method]["families"]
        for method in required_methods
    )
    if not comparison_methods_present:
        checks["comparison_methods_present"] = False
        return aggregate, checks, evidence
    checks["comparison_methods_present"] = True
    common_families = sorted(
        set.intersection(
            *(
                set(aggregate[method]["families"])
                for method in required_methods
            )
        )
    )
    maximum_collision_delta = float(gate["maximum_tmi_minus_los_collision_rate"])
    maximum_reverse_delta = float(gate["maximum_tmi_minus_los_reverse_switch_rate"])
    minimum_auc = float(gate["minimum_future_collision_risk_auc"])
    speed_effects: dict[str, float] = {}
    for family in common_families:
        tmi = aggregate["tmi_iqn"]["families"][family]
        los = aggregate["los_iqn"]["families"][family]
        speed = aggregate["speed_magnitude"]["families"][family]
        collision_delta = (
            tmi["collision_rate"]["mean"] - los["collision_rate"]["mean"]
        )
        reverse_delta = (
            tmi["reverse_switch_rate"]["mean"]
            - los["reverse_switch_rate"]["mean"]
        )
        speed_effect = abs(
            speed["collision_rate"]["mean"] - tmi["collision_rate"]["mean"]
        )
        speed_effects[family] = speed_effect
        evidence[family] = {
            "tmi_minus_los_collision_rate": collision_delta,
            "tmi_minus_los_reverse_switch_rate": reverse_delta,
            "tmi_risk_future_collision_auc": tmi[
                "risk_future_collision_auc"
            ]["mean"],
            "absolute_speed_magnitude_collision_effect": speed_effect,
        }
        checks[f"{family}.tmi_collision_not_worse_than_los"] = (
            collision_delta <= maximum_collision_delta
        )
        checks[f"{family}.tmi_reverse_switch_within_los_tolerance"] = (
            reverse_delta <= maximum_reverse_delta
        )
        checks[f"{family}.tmi_risk_auc"] = (
            tmi["risk_future_collision_auc"]["mean"] >= minimum_auc
        )
    checks["speed_magnitude_non_equivalent_collision_effect"] = bool(
        speed_effects
        and max(speed_effects.values())
        >= float(gate["minimum_speed_magnitude_collision_effect"])
    )
    return aggregate, checks, evidence
