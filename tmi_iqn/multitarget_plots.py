"""Low-saturation paper figures for multi-target gate evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = ("#4C78A8", "#E45756", "#54A24B", "#B279A2", "#72B7B2")


def _save(figure, destination: Path) -> tuple[Path, Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    png = destination.with_suffix(".png")
    pdf = destination.with_suffix(".pdf")
    figure.savefig(png, dpi=300, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return png, pdf


def plot_diagnostic_report(report_path: str | Path, output: str | Path) -> list[Path]:
    """Plot representative all-target risk, principal ID, action and distance traces."""

    report_path = Path(report_path)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    destination = Path(output)
    produced: list[Path] = []
    for family in payload["families"]:
        rows = [row for row in payload["per_episode"] if row["family"] == family]
        representative = next(
            (row for row in rows if row["metrics"]["collision"] > 0.0), rows[0]
        )
        seed = int(representative["scenario_seed"])
        step_file = report_path.parent.parent / "steps" / f"{family}_steps.jsonl"
        steps = []
        with step_file.open("r", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if int(item["scenario_seed"]) == seed:
                    steps.append(item)
        if not steps:
            continue
        time_values = np.asarray([item["time"] for item in steps], dtype=np.float64)
        target_ids = sorted(
            {
                target["target_id"]
                for item in steps
                for target in item["targets"]
                if target["target_mask"]
            }
        )
        figure, axes = plt.subplots(4, 1, figsize=(9.0, 9.5), sharex=True)
        for index, target_id in enumerate(target_ids):
            values = []
            distances = []
            for item in steps:
                row = next(
                    (
                        target
                        for target in item["targets"]
                        if target.get("target_id") == target_id
                    ),
                    None,
                )
                values.append(np.nan if row is None else row["R_i"])
                distances.append(np.nan if row is None else row["target_distance"])
            axes[0].plot(time_values, values, label=target_id, color=COLORS[index])
            axes[3].plot(time_values, distances, label=target_id, color=COLORS[index])
        categorical = {target_id: index for index, target_id in enumerate(target_ids)}
        axes[1].step(
            time_values,
            [categorical.get(item["max_risk_target_id"], -1) for item in steps],
            where="post",
            color=COLORS[0],
            label="principal target",
        )
        twin = axes[1].twinx()
        twin.plot(time_values, [item["risk"] for item in steps], color=COLORS[1], label="R")
        twin.plot(time_values, [item["alpha"] for item in steps], color=COLORS[2], label="alpha")
        axes[2].step(time_values, [item["action"] for item in steps], where="post", color=COLORS[3])
        axes[0].set_ylabel("Per-target $R_i$")
        axes[1].set_ylabel("Principal ID")
        axes[1].set_yticks(list(categorical.values()), list(categorical))
        twin.set_ylabel("R / alpha")
        axes[2].set_ylabel("Action")
        axes[3].set_ylabel("Distance")
        axes[3].set_xlabel("Time (simulator units)")
        for axis in axes:
            axis.grid(alpha=0.18)
        axes[0].legend(ncol=3, fontsize=8)
        axes[3].legend(ncol=3, fontsize=8)
        handles, labels = axes[1].get_legend_handles_labels()
        twin_handles, twin_labels = twin.get_legend_handles_labels()
        axes[1].legend(handles + twin_handles, labels + twin_labels, ncol=3, fontsize=8)
        figure.suptitle(f"{family} | seed {seed}")
        figure.tight_layout()
        produced.extend(_save(figure, destination / f"diagnostic_{family}"))
    return produced


def plot_method_comparison(
    reports: dict[str, str | Path], output: str | Path
) -> list[Path]:
    """Compare gate metrics from aligned diagnostic reports."""

    payloads = {
        method: json.loads(Path(path).read_text(encoding="utf-8"))
        for method, path in reports.items()
    }
    methods = list(payloads)
    metrics: list[tuple[str, str, str]] = [
        ("secondary_after_primary", "successful_threat_handoff_rate", "Handoff success"),
        ("frequent_risk_ranking", "collision_rate", "Ranking-change collision"),
        ("secondary_after_primary", "effective_response_time", "Effective response time"),
        ("secondary_after_primary", "safety_domain_intrusion_rate", "Domain intrusion"),
        ("secondary_after_primary", "path_length", "Path length"),
        ("frequent_risk_ranking", "action_oscillation_rate", "Action oscillation"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(12.0, 6.8))
    for axis, (family, metric, title) in zip(axes.ravel(), metrics):
        values = []
        for method in methods:
            family_payload = payloads[method]["families"][family]
            if metric in family_payload:
                values.append(family_payload[metric])
            else:
                values.append(family_payload["valid_and_solvable"][metric])
        axis.bar(methods, values, color=COLORS[: len(methods)])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.18)
        axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    return list(_save(figure, Path(output) / "method_gate_comparison"))


def plot_training_family_comparison(
    runs: dict[str, str | Path], output: str | Path
) -> list[Path]:
    """Compare final fixed-suite and family metrics from aligned training runs."""

    methods = list(runs)
    overall: dict[str, dict[str, float]] = {}
    families: dict[str, dict[str, dict[str, float]]] = {}
    for method, run_path in runs.items():
        metrics = Path(run_path) / "metrics"
        with (metrics / "evaluations.csv").open(
            "r", encoding="utf-8", newline=""
        ) as stream:
            evaluation_rows = list(csv.DictReader(stream))
        if not evaluation_rows:
            raise ValueError(f"no evaluation rows found for {method}: {metrics}")
        final_step = max(int(row["global_step"]) for row in evaluation_rows)
        final = next(
            row for row in reversed(evaluation_rows)
            if int(row["global_step"]) == final_step
        )
        overall[method] = {key: float(value) for key, value in final.items() if value}
        with (metrics / "evaluation_by_family.csv").open(
            "r", encoding="utf-8", newline=""
        ) as stream:
            family_rows = [
                row for row in csv.DictReader(stream)
                if int(row["global_step"]) == final_step
            ]
        families[method] = {
            row["scenario_family"]: {
                key: float(value) for key, value in row.items()
                if key not in {"scenario_family"} and value
            }
            for row in family_rows
        }

    metrics_to_plot = (
        (None, "success_rate", "Fixed-suite success"),
        (None, "collision_rate", "Fixed-suite collision"),
        ("dangerous_single_mutation", "collision_rate", "Dangerous mutation collision"),
        (
            "dangerous_single_mutation",
            "safety_domain_intrusion_rate",
            "Dangerous mutation intrusion",
        ),
        ("safe_change", "path_length", "Safe-change path length"),
        (
            "safe_change",
            "safety_domain_intrusion_rate",
            "Safe-change intrusion",
        ),
    )
    figure, axes = plt.subplots(2, 3, figsize=(12.0, 6.8))
    for axis, (family, metric, title) in zip(axes.ravel(), metrics_to_plot):
        values = [
            (
                overall[method][metric]
                if family is None
                else families[method][family][metric]
            )
            for method in methods
        ]
        axis.bar(methods, values, color=COLORS[: len(methods)])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.18)
        axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    return list(_save(figure, Path(output) / "fixed_suite_family_comparison"))
