"""Paper-quality static figures sourced only from :class:`EpisodeTrace`."""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from .theme import DEFAULT_THEME, Theme
from .trace_schema import EpisodeTrace


def _ownship_xy(trace: EpisodeTrace) -> np.ndarray:
    points = []
    for step in trace.steps:
        state = step.ownship.get("state") if isinstance(step.ownship, dict) else None
        if state is not None and len(state) >= 2:
            points.append(state[:2])
    return np.asarray(points, dtype=float) if points else np.empty((0, 2))


def figure1_encounter(trace: EpisodeTrace, *, theme: Theme = DEFAULT_THEME,
                      events: list[dict[str, Any]] | None = None) -> plt.Figure:
    """Canonical encounter: actual ownship/target histories and action points."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    own = _ownship_xy(trace)
    if len(own):
        ax.plot(own[:, 0], own[:, 1], color=theme.selected, linewidth=2, label="ownship actual")
    for target_id in _target_ids(trace):
        points = _target_xy(trace, target_id)
        if len(points):
            ax.plot(points[:, 0], points[:, 1], color=theme.actual, linewidth=1.5, label=f"{target_id} actual")
    for step in trace.steps:
        if isinstance(step.prediction, dict):
            selected = step.prediction.get(str(step.action.get("executed_action", -1))) if isinstance(step.action, dict) else None
            if isinstance(selected, dict):
                for target_id, points in selected.get("target_mean_positions", {}).items():
                    values = np.asarray(points, dtype=float)
                    if values.ndim == 2 and len(values):
                        ax.plot(values[:, 0], values[:, 1], "--", color=theme.predicted, linewidth=0.9, alpha=0.6)
    if events:
        switch_steps = {int(event["step"]) for event in events if event["event"] == "ground_truth_switch_event"}
        for step in trace.steps:
            if step.episode_step in switch_steps:
                point = _xy_state(step.ownship)
                if point:
                    ax.scatter(*point, marker="*", color=theme.unknown, s=80, label="behavior switch")
    domain = trace.metadata.get("ship_domain") if isinstance(trace.metadata, dict) else None
    if isinstance(domain, dict) and len(own):
        final = own[-1]
        ax.add_patch(Ellipse(final, 2 * float(domain.get("fore", 0.0)),
                                 2 * max(float(domain.get("port", 0.0)), float(domain.get("starboard", 0.0))),
                                 fill=False, linestyle=":", color=theme.uncertainty, linewidth=1.0,
                                 label="asymmetric domain envelope"))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Encounter geometry and realized trajectories")
    ax.legend(fontsize=8)
    return fig


def figure3_belief_evolution(trace: EpisodeTrace, *, theme: Theme = DEFAULT_THEME) -> plt.Figure:
    """Mode posterior evolution, switch probability, and UNKNOWN response."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = []
    series: dict[str, list[float]] = {}
    switch: list[float] = []
    for step in trace.steps:
        beliefs = step.belief if isinstance(step.belief, list) else []
        first = beliefs[0] if beliefs and isinstance(beliefs[0], dict) else {}
        probs = first.get("mode_probabilities", {})
        if not labels and isinstance(probs, dict):
            labels = list(probs)
            series = {label: [] for label in labels}
        for label in labels:
            series[label].append(float(probs.get(label, np.nan)))
        switch.append(float(first.get("switch_probability", np.nan)))
    for label, values in series.items():
        ax.plot(values, label=label, linewidth=1.2, color=theme.unknown if label == "UNKNOWN" else None)
    if any(np.isfinite(switch)):
        ax.plot(switch, "k--", label="switch probability", linewidth=1.5)
    ax.set_ylim(0, 1); ax.set_xlabel("episode step"); ax.set_ylabel("probability")
    ax.set_title("Open-set maneuver belief evolution")
    ax.legend(ncol=3, fontsize=8)
    return fig


def figure2_decision_snapshots(trace: EpisodeTrace, *, theme: Theme = DEFAULT_THEME,
                               max_snapshots: int = 6,
                               event_steps: list[int] | None = None) -> plt.Figure:
    """Show aligned snapshots around recorded decision steps."""
    if not trace.steps:
        raise ValueError("trace has no decision snapshots")
    by_step = {step.episode_step: step for step in trace.steps}
    selected_steps = event_steps[:max_snapshots] if event_steps else [step.episode_step for step in trace.steps[:max_snapshots]]
    selected = [by_step[step] for step in selected_steps if step in by_step]
    if not selected:
        selected = trace.steps[:max_snapshots]
    fig, axes = plt.subplots(1, len(selected), figsize=(2.6 * len(selected), 2.8), squeeze=False)
    all_xy = []
    for step in selected:
        state = step.ownship.get("state") if isinstance(step.ownship, dict) else None
        if state is not None: all_xy.append(state[:2])
        for target in step.targets:
            if isinstance(target, dict) and target.get("relative_position") is not None:
                all_xy.append(target["relative_position"])
    extent = np.asarray(all_xy, dtype=float) if all_xy else np.asarray([[0.0, 0.0], [1.0, 1.0]])
    margin = 2.0
    xlim = (float(extent[:, 0].min() - margin), float(extent[:, 0].max() + margin))
    ylim = (float(extent[:, 1].min() - margin), float(extent[:, 1].max() + margin))
    for ax, step in zip(axes[0], selected):
        own = _ownship_xy(EpisodeTrace(seed=trace.seed, steps=[step]))
        if len(own):
            ax.scatter(*own[0], marker="^", color=theme.selected, s=45)
        for target in step.targets:
            position = target.get("relative_position") if isinstance(target, dict) else None
            if position is not None:
                ax.scatter(position[0], position[1], color=theme.danger, s=28)
        ax.set_title(f"t={step.episode_step}")
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    fig.suptitle("Decision snapshots around recorded episode steps")
    return fig


def figure4_risk_matrix(trace: EpisodeTrace, *, theme: Theme = DEFAULT_THEME) -> plt.Figure:
    """3×5 short/long risk matrix and safe-set masks from the gate."""
    if not trace.steps or not isinstance(trace.steps[-1].risk, dict):
        raise ValueError("trace has no candidate risk output")
    risk = trace.steps[-1].risk
    short = np.asarray(risk.get("short_term_cvar", []), dtype=float)
    long = np.asarray(risk.get("long_term_cvar", []), dtype=float)
    if short.size != 15 or long.size != 15:
        raise ValueError("risk figure requires exactly 15 candidate actions")
    collision = np.asarray(risk.get("collision_probability", []), dtype=float)
    if collision.size != 15:
        raise ValueError("risk figure requires collision probability for 15 actions")
    matrix = np.stack([short, long, collision], axis=0)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.3), gridspec_kw={"width_ratios": (2.0, 1.2)})
    image = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_yticks([0, 1, 2], ["short CVaR", "long CVaR", "collision probability"]); ax.set_xlabel("action index")
    fig.colorbar(image, ax=ax, fraction=0.046)
    masks = [risk.get("short_safe_mask", []), risk.get("long_safe_mask", []), risk.get("combined_safe_mask", [])]
    if all(len(mask) == 15 for mask in masks):
        ax2.imshow(np.asarray(masks, dtype=int), aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax2.set_yticks([0, 1, 2], ["A_H", "A_L", "A_safe"]); ax2.set_xlabel("action index")
    ax.set_title("Candidate risk structure")
    action_labels = [f"{speed}×{yaw}" for speed in ("dec", "hold", "acc") for yaw in ("HP", "SP", "0", "SS", "HS")]
    ax.set_xticks(np.arange(15), action_labels, rotation=70, fontsize=7)
    selected = risk.get("selected_action")
    if selected is not None:
        ax.axvline(int(selected), color=theme.selected, linestyle="--", linewidth=1.2, label="selected action")
        ax.legend(fontsize=7)
    return fig


def figure5_causal_chain(trace: EpisodeTrace, *, theme: Theme = DEFAULT_THEME,
                         events: list[dict[str, Any]] | None = None) -> plt.Figure:
    """Timeline of causal evidence, with absent layers left unfilled."""
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    labels = ["behavior\nchange", "belief\nchange", "prediction\nchange", "risk\nranking", "safe-set\nchange", "action\nchange"]
    present = [bool(events and any(event["event"] == "ground_truth_switch_event" for event in events)), any(step.belief != "not_available" for step in trace.steps), any(step.prediction != "not_available" for step in trace.steps), any(step.risk != "not_available" for step in trace.steps), any(isinstance(step.risk, dict) and "combined_safe_mask" in step.risk for step in trace.steps), any(step.action != "not_available" for step in trace.steps)]
    for index, (label, available) in enumerate(zip(labels, present)):
        ax.scatter(index, 0, s=250, marker="o" if available else "x", color=theme.safe if available else theme.rejected)
        if index < len(labels) - 1:
            ax.annotate("", xy=(index + 0.8, 0), xytext=(index + 0.2, 0), arrowprops={"arrowstyle": "->", "color": theme.grid})
        ax.text(index, -0.18, label, ha="center", va="top", fontsize=8)
    ax.set_xlim(-0.5, len(labels) - 0.5); ax.set_ylim(-0.5, 0.35); ax.axis("off")
    ax.set_title("Observed ACBR-SIQN evidence chain")
    return fig


def _xy_state(ownship: Any) -> tuple[float, float] | None:
    try:
        state = ownship.get("state", ownship)
        return float(state[0]), float(state[1])
    except (AttributeError, TypeError, IndexError, ValueError):
        return None


def _target_ids(trace: EpisodeTrace) -> list[str]:
    ids = []
    for step in trace.steps:
        for history in step.target_histories:
            target_id = str(history.get("target_id", "target"))
            if target_id not in ids: ids.append(target_id)
    return ids


def _target_xy(trace: EpisodeTrace, target_id: str) -> np.ndarray:
    points = []
    for step in trace.steps:
        for history in step.target_histories:
            if str(history.get("target_id")) == target_id and history.get("states"):
                state = history["states"][-1]
                points.append(state[:2])
    return np.asarray(points, dtype=float) if points else np.empty((0, 2))
