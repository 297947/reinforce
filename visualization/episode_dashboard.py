"""Episode-level diagnostic dashboard built from an archived trace."""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt
import numpy as np

from .runtime_renderer import render_step
from .theme import DEFAULT_THEME, Theme
from .trace_schema import EpisodeTrace
from .colregs_panel import build_colregs_panel


def _series(trace: EpisodeTrace, section: str, key: str) -> list[float]:
    values = []
    for step in trace.steps:
        item = getattr(step, section)
        if isinstance(item, dict) and isinstance(item.get(key), (int, float)):
            values.append(float(item[key]))
        else:
            values.append(np.nan)
    return values


def build_dashboard(trace: EpisodeTrace, *, step_index: int | None = None,
                    theme: Theme = DEFAULT_THEME) -> plt.Figure:
    """Build the audit dashboard; missing data remains visibly missing."""
    if not trace.steps:
        raise ValueError("cannot build a dashboard from an empty trace")
    selected = trace.steps[-1] if step_index is None else trace.steps[step_index]
    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(2.1, 1.0))
    render_step(selected, ax=fig.add_subplot(grid[:, 0]), theme=theme)
    ax_belief = fig.add_subplot(grid[0, 1])
    belief = selected.belief
    if isinstance(belief, (list, tuple)) and belief:
        first = belief[0]
        probabilities = first.get("mode_probabilities", {}) if isinstance(first, dict) else {}
        if isinstance(probabilities, dict):
            labels = [str(label).replace("ManeuverMode.", "") for label in probabilities]
            ax_belief.bar(labels, list(probabilities.values()), color=theme.unknown)
            ax_belief.set_ylim(0, 1)
    ax_belief.set_title("Estimated maneuver belief")
    ax_belief.tick_params(axis="x", rotation=35)
    ax_risk = fig.add_subplot(grid[0, 2])
    if isinstance(selected.risk, dict):
        short = selected.risk.get("short_term_cvar", [])
        long = selected.risk.get("long_term_cvar", [])
        if short:
            ax_risk.plot(short, "o-", label="short-term CVaR", color=theme.danger)
        if isinstance(long, (list, tuple)):
            ax_risk.plot(long, "s--", label="long-term CVaR", color=theme.predicted)
    ax_risk.set_title("3×5 candidate risk")
    ax_risk.set_xlabel("action index")
    ax_risk.legend(fontsize=8)
    ax_action = fig.add_subplot(grid[1, 1:])
    ax_action.plot(_series(trace, "outcome", "navigation_reward"), label="navigation reward", color=theme.actual)
    ax_action.plot(_series(trace, "outcome", "actual_safety_cost"), label="actual safety cost", color=theme.danger)
    ax_action.set_xlabel("episode step")
    ax_action.legend(fontsize=8)
    fig.suptitle(f"ACBR-SIQN episode diagnostic · {trace.scenario_id}")
    return fig
