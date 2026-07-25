"""Standalone COLREGs panel sourced from formal decision trace fields."""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt
import numpy as np

from .theme import DEFAULT_THEME, Theme
from .trace_schema import EpisodeTrace


def build_colregs_panel(trace: EpisodeTrace, *, step_index: int | None = None,
                        theme: Theme = DEFAULT_THEME) -> plt.Figure:
    """Show role/phase/rule rank after safety filtering, never as a weighted sum."""
    if not trace.steps:
        raise ValueError("cannot build COLREGs panel from an empty trace")
    step = trace.steps[-1] if step_index is None else trace.steps[step_index]
    colregs = step.colregs if isinstance(step.colregs, dict) else {}
    contexts = colregs.get("contexts", [])
    scores = np.asarray(colregs.get("scores", []), dtype=float)
    safe = np.asarray((step.risk or {}).get("combined_safe_mask", []), dtype=bool) if isinstance(step.risk, dict) else np.array([])
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.8), constrained_layout=True,
                             gridspec_kw={"height_ratios": (1.0, 1.5)})
    ax = axes[0]
    ax.axis("off")
    rows = []
    for context in contexts:
        if not isinstance(context, dict):
            continue
        assessment = context.get("assessment", {})
        responsibility = context.get("responsibility", {})
        phase = context.get("phase", "not_available")
        rows.append([
            assessment.get("target_id", "not_available"),
            assessment.get("encounter_type", "not_available"),
            _label(responsibility),
            _label(phase),
        ])
    table = ax.table(cellText=rows or [["not_available"] * 4],
                     colLabels=["target ID", "encounter", "ownship role", "phase"],
                     loc="center", cellLoc="left")
    table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1, 1.35)
    ax.set_title("Encounter responsibility and phase")
    ax2 = axes[1]
    if scores.size == 15:
        order = np.argsort(np.where(safe, scores, np.inf), kind="stable")
        colors = [theme.safe if safe[index] else theme.rejected for index in order]
        ax2.barh(np.arange(15), scores[order], color=colors, edgecolor=theme.actual, linewidth=0.5)
        ax2.set_yticks(np.arange(15), [str(int(index)) for index in order])
        ax2.set_xlabel("COLREGs rule score (lower is preferred inside A_safe)")
        ax2.set_ylabel("action index; green = A_safe")
        selected = (step.action or {}).get("executed_action") if isinstance(step.action, dict) else None
        if selected is not None and int(selected) in order:
            ax2.axhline(int(np.flatnonzero(order == int(selected))[0]), color=theme.selected, linestyle="--", linewidth=1.5, label="final selection")
            ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, "COLREGs ranking not_available", ha="center", va="center")
        ax2.set_axis_off()
    fig.suptitle("Safety gate → COLREGs ranking → navigation-Q selection")
    return fig


def _label(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("value", "kind", "name", "role"):
            if key in value:
                return _label(value[key])
    text = str(value)
    return text.replace("EncounterPhase.", "").replace("OwnshipResponsibility.", "")
