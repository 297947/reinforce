"""Training-scenario sampling audit, validated manifest, reports, and plots."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from tmi_iqn.config import make_environment_config
from tmi_iqn.logging import git_value
from tmi_iqn.training_scenarios import (
    TrainingScenarioGenerator,
    scenario_to_dict,
    validate_training_scenario,
)


COLORS = ("#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2")

_WORKER_ENVIRONMENT_CONFIG: dict[str, Any] | None = None
_WORKER_CONFIG: dict[str, Any] | None = None


def finalize_existing_audit_provenance(
    config: dict[str, Any], output_directory: str | Path
) -> dict[str, Any]:
    """Attach resolved configuration and Git provenance to an existing audit."""

    output = Path(output_directory)
    report_path = output / "reports" / "multitarget_scenario_sampling_audit.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"existing audit report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["git_commit"] = git_value(["rev-parse", "HEAD"])
    report["git_branch"] = git_value(["branch", "--show-current"])
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {key: value for key, value in config.items() if key != "_config_path"},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    for filename in (
        "scenario_sampling_audit.json",
        "multitarget_scenario_sampling_audit.json",
    ):
        (output / "reports" / filename).write_text(payload, encoding="utf-8")
    return report


def _initialize_worker(environment_config: dict[str, Any], config: dict[str, Any]) -> None:
    global _WORKER_ENVIRONMENT_CONFIG, _WORKER_CONFIG
    _WORKER_ENVIRONMENT_CONFIG = environment_config
    _WORKER_CONFIG = config


def _validate_worker(task):
    scenario, seed = task
    assert _WORKER_ENVIRONMENT_CONFIG is not None and _WORKER_CONFIG is not None
    return validate_training_scenario(
        _WORKER_ENVIRONMENT_CONFIG, scenario, _WORKER_CONFIG, seed
    )


def _bar_plot(counts: Counter, title: str, destination: Path) -> None:
    labels = list(sorted(counts))
    values = [counts[label] for label in labels]
    figure, axis = plt.subplots(figsize=(8.0, 4.6))
    axis.bar(labels, values, color=[COLORS[index % len(COLORS)] for index in range(len(labels))])
    axis.set(title=title, ylabel="Sample count")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _histogram(values: list[float], title: str, xlabel: str, destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.hist(values, bins=min(24, max(5, int(np.sqrt(len(values))))), color=COLORS[0], alpha=0.85)
    axis.set(title=title, xlabel=xlabel, ylabel="Sample count")
    axis.grid(axis="y", alpha=0.2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def run_scenario_sampling_audit(
    config: dict[str, Any], output_directory: str | Path, sample_count: int | None = None
) -> dict[str, Any]:
    """Generate and simulator-validate a reusable method-independent scenario pool."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {key: value for key, value in config.items() if key != "_config_path"},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    count = int(config["scenario_audit"]["sample_count"] if sample_count is None else sample_count)
    seed = int(config["scenario_audit"]["seed"])
    generator = TrainingScenarioGenerator(config, seed)
    # Audits must never consume an earlier manifest.
    generator.manifest_by_stage.clear()
    environment_config = make_environment_config(config)
    rng = np.random.default_rng(seed + 1)
    accepted_by_slot: dict[int, Any] = {}
    rejected = Counter()
    raw_validation = Counter()
    attempts = 0
    pending: dict[int, tuple[int, str, Any]] = {}
    for slot in range(count):
        global_step = int(rng.integers(0, int(config["max_environment_steps"])))
        scenario = generator.sample(global_step)
        pending[slot] = (global_step, scenario.metadata.scenario_family, scenario)
    workers = max(1, int(config["scenario_audit"].get("workers", 1)))
    retries = int(config["scenario_audit"].get("retries_per_slot", 20))
    executor = (
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_worker,
            initargs=(environment_config, config),
        )
        if workers > 1
        else None
    )
    try:
        for retry in range(retries):
            if not pending:
                break
            slots = list(pending)
            tasks = [
                (pending[slot][2], seed + attempts + index + 1000)
                for index, slot in enumerate(slots)
            ]
            results = (
                list(executor.map(_validate_worker, tasks, chunksize=4))
                if executor is not None
                else [
                    validate_training_scenario(environment_config, item[0], config, item[1])
                    for item in tasks
                ]
            )
            attempts += len(tasks)
            next_pending: dict[int, tuple[int, str, Any]] = {}
            for slot, (scenario, validation) in zip(slots, results):
                raw_validation["attempts"] += 1
                raw_validation["dangerous"] += int(validation.potential_conflict)
                raw_validation["solvable"] += int(validation.solvable)
                raw_validation["invalid_geometry"] += int(validation.invalid_geometry)
                raw_validation["clearly_unsolvable"] += int(validation.clearly_unsolvable)
                raw_validation["adequate_response_window"] += int(
                    validation.available_response_steps is None
                    or validation.available_response_steps
                    >= int(config["scenario_validation"].get("minimum_response_steps", 1))
                )
                global_step, requested_family, _ = pending[slot]
                rejection = None
                if validation.invalid_geometry:
                    rejection = "invalid_geometry"
                elif not validation.maneuver_triggered:
                    rejection = "maneuver_not_triggered"
                elif (
                    scenario.metadata.maneuver_trigger_step is not None
                    and validation.pretrend_steps
                    < int(config["scenario_validation"]["minimum_pretrend_steps"])
                ):
                    rejection = "insufficient_pretrend"
                elif not validation.potential_conflict:
                    rejection = "no_validated_conflict"
                elif not validation.solvable:
                    rejection = "unsolvable"
                if rejection is None:
                    accepted_by_slot[slot] = scenario
                else:
                    rejected[rejection] += 1
                    replacement = generator.sample_family(requested_family, global_step)
                    next_pending[slot] = (global_step, requested_family, replacement)
            pending = next_pending
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    accepted = [accepted_by_slot[index] for index in sorted(accepted_by_slot)]
    if len(accepted) != count:
        unresolved_families = Counter(
            item[1] for item in pending.values()
        )
        raise RuntimeError(
            f"scenario audit accepted only {len(accepted)}/{count} after {attempts} attempts; "
            f"unresolved slots={len(pending)}, families={dict(unresolved_families)}"
        )

    manifest = output / "validated_scenarios.jsonl"
    with manifest.open("w", encoding="utf-8") as stream:
        for scenario in accepted:
            stream.write(json.dumps(scenario_to_dict(scenario), ensure_ascii=False) + "\n")

    families = Counter(item.metadata.scenario_family for item in accepted)
    encounters = Counter(item.metadata.encounter_type for item in accepted)
    maneuvers = Counter(item.metadata.maneuver_type for item in accepted)
    difficulties = Counter(item.metadata.scenario_difficulty for item in accepted)
    target_counts = Counter(str(item.metadata.target_count) for item in accepted)
    dangerous = sum(item.metadata.maneuver_is_dangerous for item in accepted)
    safe = sum(item.metadata.scenario_family == "safe_change" for item in accepted)
    multi = sum(item.metadata.scenario_family == "multi_target_mutation" for item in accepted)
    conflict = sum(item.metadata.potential_conflict_validated for item in accepted)
    solvable = sum(item.metadata.scenario_solvable for item in accepted)
    multi = sum(item.metadata.target_count > 1 for item in accepted)
    raw_count = max(int(raw_validation["attempts"]), 1)
    mirror_counts = Counter(item.metadata.mirror for item in accepted)
    switch_counts = Counter(
        str(item.metadata.expected_risk_switch_count) for item in accepted
    )
    handoff_intervals = [
        int(item.metadata.risk_handoff_interval_steps)
        for item in accepted
        if item.metadata.risk_handoff_interval_steps is not None
    ]
    trigger_steps = [
        int(item.metadata.maneuver_trigger_step)
        for item in accepted
        if item.metadata.maneuver_trigger_step is not None
    ]
    available_times = [
        float(item.metadata.available_response_time)
        for item in accepted
        if item.metadata.available_response_time is not None
    ]
    report = {
        "sample_count": count,
        "attempts": attempts,
        "seed": seed,
        "git_commit": git_value(["rev-parse", "HEAD"]),
        "git_branch": git_value(["branch", "--show-current"]),
        "manifest": str(manifest.resolve()),
        "family_counts": dict(families),
        "family_fractions": {key: value / count for key, value in families.items()},
        "encounter_counts": dict(encounters),
        "maneuver_counts": dict(maneuvers),
        "difficulty_counts": dict(difficulties),
        "target_count_distribution": dict(target_counts),
        "dangerous_fraction": dangerous / count,
        "safe_change_fraction": safe / count,
        "multi_target_mutation_fraction": multi / count,
        "validated_conflict_fraction": conflict / count,
        "solvable_fraction": solvable / count,
        "rejections": dict(rejected),
        "mirror_counts": dict(mirror_counts),
        "risk_switch_count_distribution": dict(switch_counts),
        "risk_handoff_interval_steps": handoff_intervals,
        "maneuver_trigger_steps": trigger_steps,
        "available_response_times": available_times,
        "raw_candidate_rates": {
            "danger_valid_rate": raw_validation["dangerous"] / raw_count,
            "solvable_rate": raw_validation["solvable"] / raw_count,
            "unsolvable_rate": raw_validation["clearly_unsolvable"] / raw_count,
            "invalid_geometry_rate": raw_validation["invalid_geometry"] / raw_count,
            "adequate_response_window_rate": raw_validation["adequate_response_window"] / raw_count,
        },
    }
    thresholds = config["scenario_distribution"]
    gate = config.get("multitarget_gate", {})
    report["thresholds_passed"] = bool(
        report["dangerous_fraction"] >= float(thresholds["minimum_dangerous_fraction"])
        and report["safe_change_fraction"] >= float(thresholds["minimum_safe_fraction"])
        and report["multi_target_mutation_fraction"]
        >= float(thresholds["minimum_multi_target_mutation_fraction"])
        and report["validated_conflict_fraction"]
        >= float(thresholds["minimum_conflict_fraction"])
        and report["raw_candidate_rates"]["danger_valid_rate"]
        >= float(gate.get("danger_valid_rate", 0.90))
        and report["raw_candidate_rates"]["solvable_rate"]
        >= float(gate.get("solvable_rate", 0.85))
        and report["raw_candidate_rates"]["unsolvable_rate"]
        <= float(gate.get("maximum_unsolvable_rate", 0.05))
        and report["raw_candidate_rates"]["invalid_geometry_rate"]
        <= float(gate.get("maximum_invalid_geometry_rate", 0.05))
    )
    reports = output / "reports"
    plots = output / "plots"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "scenario_sampling_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (reports / "multitarget_scenario_sampling_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown = [
        "# TMI-IQN v2 scenario sampling audit",
        "",
        f"- Accepted: {count} / attempts: {attempts}",
        f"- Dangerous maneuver fraction: {report['dangerous_fraction']:.4f}",
        f"- Safe-change fraction: {report['safe_change_fraction']:.4f}",
        f"- Multi-target mutation fraction: {report['multi_target_mutation_fraction']:.4f}",
        f"- Validated conflict fraction: {report['validated_conflict_fraction']:.4f}",
        f"- Solvable fraction: {report['solvable_fraction']:.4f}",
        f"- Raw danger-valid rate: {report['raw_candidate_rates']['danger_valid_rate']:.4f}",
        f"- Raw finite-action solvable rate: {report['raw_candidate_rates']['solvable_rate']:.4f}",
        f"- Raw clearly-unsolvable rate: {report['raw_candidate_rates']['unsolvable_rate']:.4f}",
        f"- Raw invalid-geometry rate: {report['raw_candidate_rates']['invalid_geometry_rate']:.4f}",
        f"- Admission thresholds passed: **{report['thresholds_passed']}**",
        "",
        "Validation uses actual simulator rollouts and is not exposed to policy inputs or TMI risk.",
    ]
    (reports / "scenario_sampling_audit.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    (reports / "multitarget_scenario_sampling_audit.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    _bar_plot(families, "Training scenario families", plots / "training_scenario_distribution.png")
    _bar_plot(maneuvers, "Single-maneuver primitives", plots / "maneuver_distribution.png")
    _bar_plot(encounters, "Encounter distribution", plots / "encounter_distribution.png")
    _bar_plot(difficulties, "Curriculum stage distribution", plots / "scenario_difficulty_distribution.png")
    _bar_plot(target_counts, "Target-vessel count distribution", plots / "target_count_distribution.png")
    danger_safe = Counter(
        "dangerous" if item.metadata.maneuver_is_dangerous else (
            "safe_change" if item.metadata.scenario_family == "safe_change" else "stable_or_disturbance"
        )
        for item in accepted
    )
    _bar_plot(danger_safe, "Dangerous and safe maneuver balance", plots / "dangerous_safe_distribution.png")
    trigger_times = [
        float(item.metadata.maneuver_trigger_time)
        for item in accepted
        if item.metadata.maneuver_trigger_time is not None
    ]
    magnitudes = [
        item.metadata.maneuver_magnitude
        for item in accepted
        if item.metadata.maneuver_type != "NONE"
    ]
    _histogram(trigger_times, "Maneuver trigger-time distribution", "Time (s)", plots / "maneuver_trigger_distribution.png")
    _histogram(magnitudes, "Maneuver magnitude distribution", "Configured command magnitude", plots / "maneuver_magnitude_distribution.png")
    _bar_plot(
        Counter({"validated_conflict": conflict, "not_validated": count - conflict}),
        "Conflict validation",
        plots / "conflict_validation_rate.png",
    )
    _bar_plot(
        Counter({"solvable": solvable, "unsolvable": count - solvable}),
        "Scenario solvability",
        plots / "scenario_solvability_rate.png",
    )
    _bar_plot(
        switch_counts,
        "Configured risk-ranking switch count",
        plots / "risk_switch_count_distribution.png",
    )
    if handoff_intervals:
        _histogram(
            handoff_intervals,
            "Primary-to-secondary risk handoff interval",
            "Decision steps",
            plots / "risk_handoff_interval_distribution.png",
        )
    if available_times:
        _histogram(
            available_times,
            "Available response-time window",
            "Time (s)",
            plots / "available_response_time_distribution.png",
        )
    _bar_plot(
        Counter(
            {
                "solvable": raw_validation["solvable"],
                "clearly_unsolvable": raw_validation["clearly_unsolvable"],
                "invalid_geometry": raw_validation["invalid_geometry"],
            }
        ),
        "Raw candidate solvability",
        plots / "scenario_solvability.png",
    )
    _bar_plot(
        families,
        "Multi-target training scenario distribution",
        plots / "multitarget_scenario_distribution.png",
    )
    return report
