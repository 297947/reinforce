"""Optional frame renderer; video encoding is intentionally explicit."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt

from .runtime_renderer import render_step
from .theme import DEFAULT_THEME, Theme
from .trace_schema import EpisodeTrace


def render_frames(trace: EpisodeTrace, output_dir: str | Path, *, theme: Theme = DEFAULT_THEME) -> list[Path]:
    """Write deterministic PNG frames with one trace step per frame."""
    directory = Path(output_dir); directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for step in trace.steps:
        fig, ax = plt.subplots(figsize=(7, 6))
        render_step(step, ax=ax, theme=theme)
        path = directory / f"frame_{step.episode_step:05d}.png"
        fig.savefig(path, dpi=150); plt.close(fig); paths.append(path)
    return paths
