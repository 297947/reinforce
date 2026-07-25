"""Colorblind-safe maritime trajectory, TMI mechanism, comparison, and animation plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np


WATER = "#EAF4F7"
OWN = "#0072B2"
TARGETS = ("#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
NEUTRAL = "#5F6B6D"


LABELS = {
    "en": {
        "ownship": "Ownship",
        "target": "Target vessel",
        "event": "Maneuver",
        "goal": "Goal",
        "distance": "Distance (m)",
        "risk": "Risk / alpha",
        "innovation": "Innovation",
    },
    "zh": {
        "ownship": "本艇",
        "target": "目标船",
        "event": "突发机动",
        "goal": "目标点",
        "distance": "距离（米）",
        "risk": "风险 / 分位上界",
        "innovation": "运动创新",
    },
}


def _language(language: str) -> str:
    if language not in LABELS:
        raise ValueError("language must be 'en' or 'zh'")
    if language == "zh":
        available = {item.name for item in font_manager.fontManager.ttflist}
        candidates = ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei")
        selected = next((name for name in candidates if name in available), None)
        if selected is None:
            return "en"
        plt.rcParams["font.sans-serif"] = [selected]
    return language


def _save(fig: plt.Figure, base: Path) -> tuple[Path, Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    png = base.with_suffix(".png")
    pdf = base.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def _vessel_polygon(position: Sequence[float], heading: float, length: float = 1.5) -> np.ndarray:
    shape = np.asarray([[0.7, 0.0], [-0.5, 0.35], [-0.35, 0.0], [-0.5, -0.35]]) * length
    cosine, sine = np.cos(heading), np.sin(heading)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]])
    return shape @ rotation.T + np.asarray(position)


def plot_trajectory(
    trace: dict[str, Any],
    destination: str | Path,
    language: str = "en",
) -> tuple[Path, Path]:
    """Render a clean top-view trajectory without predicted paths or CPA overlays."""

    language = _language(language)
    labels = LABELS[language]
    steps = trace["steps"]
    fig, axis = plt.subplots(figsize=(7.2, 6.2))
    axis.set_facecolor(WATER)
    own_positions = np.asarray([item["ownship_position"] for item in steps])
    axis.plot(own_positions[:, 0], own_positions[:, 1], color=OWN, lw=2.2, label=labels["ownship"])
    target_ids = sorted({target_id for item in steps for target_id in item["target_positions"]})
    for index, target_id in enumerate(target_ids):
        positions = np.asarray(
            [item["target_positions"].get(target_id, [np.nan, np.nan]) for item in steps]
        )
        axis.plot(
            positions[:, 0], positions[:, 1], color=TARGETS[index % len(TARGETS)],
            lw=1.8, ls="--", label=f"{labels['target']} {target_id}",
        )
        final_index = np.where(np.isfinite(positions[:, 0]))[0]
        if final_index.size:
            row = steps[int(final_index[-1])]
            polygon = _vessel_polygon(
                positions[final_index[-1]], row["target_headings"].get(target_id, 0.0)
            )
            axis.add_patch(Polygon(polygon, closed=True, color=TARGETS[index % len(TARGETS)], alpha=0.8))
    final = steps[-1]
    axis.add_patch(
        Polygon(
            _vessel_polygon(final["ownship_position"], final["ownship_heading"]),
            closed=True, color=OWN, alpha=0.9,
        )
    )
    axis.add_patch(
        Circle(
            final["ownship_position"], trace["safety_radius"], fill=False,
            color=OWN, alpha=0.35, lw=1.2,
        )
    )
    goal = trace["goal"]
    axis.scatter(goal[0], goal[1], marker="*", s=150, color="#F0E442", edgecolor=NEUTRAL, label=labels["goal"])
    event_step = trace.get("maneuver_step")
    if event_step is not None and event_step < len(steps):
        event = steps[event_step]
        first_target = next(iter(event["target_positions"].values()), None)
        if first_target is not None:
            axis.scatter(first_target[0], first_target[1], marker="X", s=90, color="#CC79A7", label=labels["event"])
    title = (
        f"{trace['method']} | {trace['scenario']} | seed {trace['seed']}\n"
        f"success={trace['metrics']['success']}  collision={trace['metrics']['collision']}  "
        f"min distance={trace['metrics']['minimum_distance']:.2f} m  "
        f"path={trace['metrics']['path_length']:.2f} m  "
        f"response={trace['metrics']['response_time']:.2f} s"
    )
    axis.set(title=title, xlabel="East / x (m)", ylabel="North / y (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color="white", lw=1.0)
    axis.legend(fontsize=8, loc="best")
    return _save(fig, Path(destination))


def plot_tmi_mechanism(
    trace: dict[str, Any], destination: str | Path, language: str = "en"
) -> tuple[Path, Path]:
    """Plot readable grouped time series with an explicit maneuver marker."""

    language = _language(language)
    labels = LABELS[language]
    steps = trace["steps"]
    time = np.asarray([item["time"] for item in steps])
    fig, axes = plt.subplots(4, 1, figsize=(8.0, 9.2), sharex=True)
    series = {
        name: np.asarray([item[name] for item in steps], dtype=np.float64)
        for name in (
            "q", "q_hat", "omega", "omega_hat", "m_q", "m_omega", "m",
            "c", "h", "risk", "alpha", "ownship_heading", "ownship_speed",
            "action", "minimum_distance",
        )
    }
    axes[0].plot(time, series["q"], label=r"$q$")
    axes[0].plot(time, series["q_hat"], label=r"$\hat q$", ls="--")
    twin = axes[0].twinx()
    twin.plot(time, series["omega"], label=r"$\omega$", color=TARGETS[1], alpha=0.7)
    twin.plot(time, series["omega_hat"], label=r"$\hat\omega$", color=TARGETS[2], ls="--")
    axes[0].set_ylabel("Closing speed")
    twin.set_ylabel("LOS rate")
    axes[0].legend(loc="upper left", ncol=2)
    twin.legend(loc="upper right", ncol=2)
    for name, color in (("m_q", OWN), ("m_omega", TARGETS[1]), ("m", TARGETS[2])):
        axes[1].plot(time, series[name], label=name, color=color)
    axes[1].set_ylabel(labels["innovation"])
    axes[1].legend(ncol=3)
    for name, color in (("c", TARGETS[0]), ("h", TARGETS[2]), ("risk", "#000000"), ("alpha", OWN)):
        axes[2].plot(time, series[name], label=name, color=color)
    axes[2].set_ylabel(labels["risk"])
    axes[2].legend(ncol=4)
    axes[3].plot(time, series["minimum_distance"], color=NEUTRAL, label=labels["distance"])
    action_axis = axes[3].twinx()
    action_axis.step(time, series["action"], where="post", color=OWN, alpha=0.65, label="Action")
    axes[3].set(ylabel=labels["distance"], xlabel="Time (s)")
    action_axis.set_ylabel("Action index")
    event_step = trace.get("maneuver_step")
    if event_step is not None and event_step < len(time):
        for axis in axes:
            axis.axvline(time[event_step], color="#CC79A7", ls=":", lw=1.5)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle(f"TMI mechanism | {trace['scenario']} | seed {trace['seed']}")
    fig.tight_layout()
    return _save(fig, Path(destination))


def save_animation(
    trace: dict[str, Any], destination: str | Path, language: str = "en"
) -> Path:
    """Save MP4 when FFmpeg is available, otherwise a GIF without failing evaluation."""

    language = _language(language)
    steps = trace["steps"]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(6.5, 5.5))

    def draw(frame: int) -> None:
        axis.clear()
        axis.set_facecolor(WATER)
        shown = steps[: frame + 1]
        own = np.asarray([item["ownship_position"] for item in shown])
        axis.plot(own[:, 0], own[:, 1], color=OWN, lw=2.0)
        target_ids = sorted(shown[-1]["target_positions"])
        for index, target_id in enumerate(target_ids):
            target = np.asarray([item["target_positions"].get(target_id, [np.nan, np.nan]) for item in shown])
            axis.plot(target[:, 0], target[:, 1], ls="--", color=TARGETS[index % len(TARGETS)])
        current = shown[-1]
        axis.scatter(*trace["goal"], marker="*", s=120, color="#F0E442")
        axis.add_patch(Circle(current["ownship_position"], trace["safety_radius"], fill=False, color=OWN, alpha=0.35))
        event = trace.get("maneuver_step")
        event_text = " | MANEUVER" if event is not None and frame >= event else ""
        axis.set_title(
            f"R={current['risk']:.3f}  alpha={current['alpha']:.3f}  "
            f"action={current['action']}{event_text}"
        )
        axis.set(xlim=(0, 50), ylim=(0, 50), xlabel="x (m)", ylabel="y (m)")
        axis.set_aspect("equal")
        axis.grid(color="white")

    animation = FuncAnimation(fig, draw, frames=len(steps), interval=100)
    try:
        import imageio_ffmpeg

        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        output = destination.with_suffix(".mp4")
        animation.save(output, writer=FFMpegWriter(fps=10, bitrate=1800), dpi=140)
    except (ImportError, FileNotFoundError, RuntimeError, OSError):
        output = destination.with_suffix(".gif")
        animation.save(output, writer=PillowWriter(fps=8), dpi=110)
    finally:
        plt.close(fig)
    return output


def plot_method_comparison(rows: list[dict[str, Any]], output: str | Path) -> list[Path]:
    """Generate consistent method comparison figures from aggregate report rows."""

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    methods = sorted({row["method"] for row in rows})
    metrics = (
        ("success_rate_mean", "collision_rate_mean", "success_collision_comparison"),
        ("minimum_distance_mean", None, "minimum_distance_comparison"),
        ("response_time_mean", None, "response_time_comparison"),
        ("path_length_mean", None, "path_length_comparison"),
        ("unseen_performance_drop", None, "unseen_motion_degradation"),
        ("relative_path_length_increase", None, "far_range_overavoidance"),
    )
    produced: list[Path] = []
    for primary, secondary, filename in metrics:
        values = []
        second_values = []
        for method in methods:
            subset = [row for row in rows if row["method"] == method]
            values.append(np.nanmean([float(row.get(primary, np.nan)) for row in subset]))
            if secondary:
                second_values.append(np.nanmean([float(row.get(secondary, np.nan)) for row in subset]))
        fig, axis = plt.subplots(figsize=(7.2, 4.2))
        x = np.arange(len(methods))
        width = 0.35 if secondary else 0.6
        axis.bar(x - (width / 2 if secondary else 0), values, width, color=OWN, label=primary)
        if secondary:
            axis.bar(x + width / 2, second_values, width, color=TARGETS[0], label=secondary)
        axis.set_xticks(x, methods, rotation=20, ha="right")
        axis.set_title(filename.replace("_", " ").title())
        axis.grid(axis="y", alpha=0.2)
        axis.legend()
        png, _ = _save(fig, destination / filename)
        produced.append(png)
    return produced
