"""Training diagnostics saved as high-resolution raster and vector figures."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"primary": "#0072B2", "danger": "#D55E00", "safe": "#009E73"}


def _read(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return {}
    numeric: dict[str, np.ndarray] = {}
    for key in rows[0]:
        try:
            numeric[key] = np.asarray(
                [float(row[key]) for row in rows], dtype=np.float64
            )
        except (TypeError, ValueError):
            continue
    return numeric


def _smooth(values: np.ndarray, window: int = 20) -> np.ndarray:
    if values.size <= 1:
        return values.copy()
    window = max(1, min(window, values.size))
    result = np.empty_like(values)
    for index in range(values.size):
        start = max(0, index - window + 1)
        result[index] = values[start : index + 1].mean()
    return result


def _save(fig: plt.Figure, destination: Path, vector: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    if vector:
        fig.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def generate_training_plots(run_directory: str | Path) -> list[Path]:
    """Generate loss, performance and safety diagnostics from persisted CSVs."""

    run = Path(run_directory)
    updates = _read(run / "metrics" / "train_updates.csv")
    episodes = _read(run / "metrics" / "train_episodes.csv")
    evaluations = _read(run / "metrics" / "evaluations.csv")
    output = run / "plots"
    produced: list[Path] = []

    if updates:
        x = updates["update_step"]
        loss = updates["loss"]
        smooth = _smooth(loss)
        specifications = (
            ("loss_raw.png", ((loss, "Raw loss", 0.35),), "Quantile Huber loss"),
            ("loss_smoothed.png", ((loss, "Raw loss", 0.2), (smooth, "Moving average", 1.0)), "Smoothed quantile Huber loss"),
        )
        for filename, series, title in specifications:
            fig, axis = plt.subplots(figsize=(7.2, 4.2))
            for values, label, alpha in series:
                axis.plot(x, values, label=label, alpha=alpha, color=COLORS["primary"])
            axis.set(xlabel="Optimizer update", ylabel="Loss", title=title)
            axis.grid(alpha=0.2)
            axis.legend()
            path = output / filename
            _save(fig, path, vector=True)
            produced.append(path)
        fig, left = plt.subplots(figsize=(7.2, 4.2))
        right = left.twinx()
        left.plot(x, smooth, color=COLORS["primary"], label="Loss (smoothed)")
        right.plot(x, updates["mean_abs_td_error"], color=COLORS["danger"], label="Mean |TD error|")
        left.set(xlabel="Optimizer update", ylabel="Loss", title="Loss and temporal-difference error")
        right.set_ylabel("Mean absolute TD error")
        left.grid(alpha=0.2)
        fig.legend(loc="upper right", bbox_to_anchor=(0.92, 0.9))
        path = output / "loss_and_td_error.png"
        _save(fig, path, vector=True)
        produced.append(path)

    if episodes:
        episode = episodes["episode"]
        figures = (
            ("reward_curve.png", ((episodes["reward"], "Reward", COLORS["primary"]),), "Episode reward"),
            ("success_collision_curve.png", ((episodes["success"], "Success", COLORS["safe"]), (episodes["collision"], "Collision", COLORS["danger"])), "Success and collision"),
            ("min_distance_curve.png", ((episodes["min_distance"], "Minimum distance", COLORS["primary"]),), "Minimum vessel distance"),
            ("path_efficiency_curve.png", ((episodes["path_length"], "Path length", COLORS["primary"]),), "Path efficiency"),
        )
        for filename, series, title in figures:
            fig, axis = plt.subplots(figsize=(7.2, 4.2))
            for values, label, color in series:
                axis.plot(episode, _smooth(values), label=label, color=color)
            axis.set(xlabel="Episode", title=title)
            axis.grid(alpha=0.2)
            axis.legend()
            path = output / filename
            _save(fig, path)
            produced.append(path)

        with (run / "metrics" / "train_episodes.csv").open(
            "r", encoding="utf-8", newline=""
        ) as stream:
            categorical_rows = list(csv.DictReader(stream))
        categorical = (
            ("scenario_family", "training_scenario_distribution.png", "Training scenario families"),
            ("maneuver_type", "maneuver_distribution.png", "Maneuver primitives"),
            ("encounter_type", "encounter_distribution.png", "Encounter categories"),
            ("scenario_difficulty", "scenario_difficulty_distribution.png", "Curriculum stages"),
        )
        for field, filename, title in categorical:
            counts = Counter(row[field] for row in categorical_rows if row.get(field))
            if not counts:
                continue
            labels = sorted(counts)
            fig, axis = plt.subplots(figsize=(7.2, 4.2))
            axis.bar(labels, [counts[label] for label in labels], color=COLORS["primary"])
            axis.set(title=title, ylabel="Episodes")
            axis.tick_params(axis="x", rotation=25)
            axis.grid(axis="y", alpha=0.2)
            path = output / filename
            _save(fig, path, vector=True)
            produced.append(path)

    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    if evaluations:
        x = evaluations["global_step"]
        axis.plot(x, evaluations["success_rate"], label="Success rate", color=COLORS["safe"])
        axis.plot(x, evaluations["collision_rate"], label="Collision rate", color=COLORS["danger"])
    axis.set(xlabel="Environment step", ylabel="Rate", title="Evaluation metrics")
    axis.grid(alpha=0.2)
    axis.legend() if evaluations else None
    path = output / "eval_metrics_curve.png"
    _save(fig, path)
    produced.append(path)
    return produced
