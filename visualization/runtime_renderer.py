"""Fast runtime renderer for debugging only; it never computes policy values."""

from __future__ import annotations

from typing import Any, Mapping
import matplotlib.pyplot as plt
import numpy as np

from .theme import DEFAULT_THEME, Theme
from .trace_schema import StepTrace


def _xy(value: Any) -> tuple[float, float] | None:
    if isinstance(value, Mapping):
        value = value.get("state", value.get("position"))
    if value is None or isinstance(value, str):
        return None
    try:
        return float(value[0]), float(value[1])
    except (TypeError, IndexError, ValueError):
        return None


def render_step(step: StepTrace, *, ax: Any = None, theme: Theme = DEFAULT_THEME,
                show_obstacles: bool = True, show_actual_trajectories: bool = True,
                show_belief: bool = True, show_debug_text: bool = False) -> Any:
    """Render one trace snapshot, with optional presentation-only layers."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    ax.clear()
    own = _xy(step.ownship)
    if own:
        ax.scatter(*own, s=85, marker="^", color=theme.selected, label="ownship")
    if show_obstacles:
        for obstacle in step.obstacles:
            position = _xy(obstacle)
            if position:
                radius = float(obstacle.get("radius", 0.0))
                ax.add_patch(plt.Circle(position, radius, color=theme.obstacle, alpha=0.25))
    for target in step.targets:
        position = _xy(target.get("relative_position"))
        if own and position:
            position = (own[0] + position[0], own[1] + position[1])
        if position:
            ax.scatter(*position, s=55, marker="o", color=theme.danger, label="target")
    if show_actual_trajectories:
        for history in step.target_histories:
            states = history.get("states", ())
            points = np.asarray([[state[0], state[1]] for state in states], dtype=float) if states else np.empty((0, 2))
            if len(points):
                ax.plot(points[:, 0], points[:, 1], color=theme.actual, linewidth=1.2, alpha=0.75)
    if show_belief and isinstance(step.belief, Mapping):
        ax.text(0.02, 0.98, "belief available", transform=ax.transAxes, va="top", color=theme.unknown)
    if show_debug_text:
        ax.text(0.02, 0.02, f"step={step.episode_step}", transform=ax.transAxes, color=theme.grid)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="best")
    return ax
