"""Buffered CSV, TensorBoard, metadata, and run-directory utilities."""

from __future__ import annotations

import csv
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch
import yaml


CSV_SCHEMAS: dict[str, tuple[str, ...]] = {
    "train_episodes": (
        "episode", "global_step", "global_step_start", "global_step_end",
        "environment_steps_this_episode", "optimization_updates", "wall_clock_time",
        "reward", "episode_length", "success",
        "collision", "timeout", "min_distance", "path_length",
        "navigation_time", "cumulative_turn", "cumulative_speed_change",
        "mean_alpha", "min_alpha", "max_alpha", "mean_R", "mean_m",
        "mean_c", "mean_h", "epsilon", "steps_per_second",
        "scenario_id", "scenario_family", "encounter_type", "target_count",
        "maneuver_type", "maneuver_direction", "maneuver_is_dangerous",
        "maneuver_trigger_step", "maneuver_trigger_time", "maneuver_magnitude",
        "initial_distance", "initial_relative_bearing", "initial_relative_speed",
        "potential_conflict_validated", "scenario_solvable", "scenario_difficulty",
        "scenario_seed", "mirror", "pattern", "maneuver_trigger_steps",
        "expected_risk_switch_count", "risk_handoff_interval_steps",
        "estimated_last_safe_response_step", "available_response_steps",
        "available_response_time", "invalid_geometry", "clearly_unsolvable",
        "pre_maneuver_reference_action", "first_action_change_step",
        "first_action_response_time", "effective_response_step",
        "effective_response_time", "response_success",
        "safety_domain_intrusion",
    ),
    "train_updates": (
        "update_step", "global_step", "loss", "loss_moving_average",
        "mean_abs_td_error", "gradient_norm", "learning_rate", "replay_size",
    ),
    "evaluations": (
        "episode", "global_step", "episodes", "reward", "success_rate",
        "collision_rate", "min_distance", "path_length", "response_time",
        "safety_domain_intrusion_rate", "colregs_violation_rate",
    ),
    "evaluation_by_family": (
        "episode", "global_step", "scenario_family", "episodes", "reward",
        "success_rate", "collision_rate", "min_distance", "path_length",
        "safety_domain_intrusion_rate", "colregs_violation_rate",
    ),
    "risk_statistics": (
        "episode", "global_step", "m_q_mean", "m_omega_mean", "m_mean",
        "base_threat_c", "innovation_threat_h", "risk_R", "alpha_mean",
        "alpha_min", "alpha_max", "risk_activation_rate",
    ),
    "checkpoint_scores": (
        "episode", "global_step", "checkpoint", "reward", "success_rate",
        "collision_rate", "safety_score",
    ),
}


class BufferedCSV:
    """Append rows safely and flush at a configurable interval."""

    def __init__(self, path: Path, fields: Iterable[str], flush_interval: int):
        self.path = path
        self.fields = tuple(fields)
        self.flush_interval = max(1, int(flush_interval))
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.exists() and path.stat().st_size > 0
        self.stream = path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=self.fields)
        if not existed:
            self.writer.writeheader()
            self.stream.flush()
        self.pending = 0

    def write(self, row: dict[str, Any]) -> None:
        missing = set(self.fields).difference(row)
        if missing:
            raise ValueError(f"CSV row for {self.path.name} misses {sorted(missing)}")
        self.writer.writerow({field: row[field] for field in self.fields})
        self.pending += 1
        if self.pending >= self.flush_interval:
            self.flush()

    def flush(self) -> None:
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.pending = 0

    def close(self) -> None:
        if not self.stream.closed:
            self.flush()
            self.stream.close()


class ExperimentLogger:
    """Own all persistent training streams for one experiment run."""

    def __init__(self, run_directory: Path, config: dict[str, Any], resume: bool):
        self.run_directory = run_directory
        for name in (
            "checkpoints/periodic", "metrics", "plots", "trajectories",
            "videos", "logs", "reports",
        ):
            (run_directory / name).mkdir(parents=True, exist_ok=True)
        flush_interval = int(config["flush_interval"])
        self.csv = {
            name: BufferedCSV(
                run_directory / "metrics" / f"{name}.csv", fields, flush_interval
            )
            for name, fields in CSV_SCHEMAS.items()
        }
        self.tensorboard = None
        self.scenario_events = (
            run_directory / "metrics" / "scenario_events.jsonl"
        ).open("a", encoding="utf-8")
        self.multitarget_steps = (
            run_directory / "metrics" / "multitarget_steps.jsonl"
        ).open("a", encoding="utf-8")
        if bool(config.get("tensorboard", True)):
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                self.tensorboard = None
            else:
                self.tensorboard = SummaryWriter(run_directory / "logs" / "tensorboard")
        if not resume:
            (run_directory / "config.yaml").write_text(
                yaml.safe_dump(
                    {key: value for key, value in config.items() if key != "_config_path"},
                    sort_keys=False,
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

    def write(self, name: str, row: dict[str, Any]) -> None:
        self.csv[name].write(row)

    def scalar(self, tag: str, value: float, step: int) -> None:
        if self.tensorboard is not None:
            self.tensorboard.add_scalar(tag, value, step)

    def write_scenario_event(self, event: dict[str, Any]) -> None:
        """Append one factual target maneuver event for mechanism auditing."""

        self.scenario_events.write(json.dumps(event, ensure_ascii=False) + "\n")

    def write_multitarget_step(self, event: dict[str, Any]) -> None:
        """Append one complete multi-target mechanism/action diagnostic row."""

        self.multitarget_steps.write(json.dumps(event, ensure_ascii=False) + "\n")

    def flush(self) -> None:
        for writer in self.csv.values():
            writer.flush()
        if self.tensorboard is not None:
            self.tensorboard.flush()
        self.scenario_events.flush()
        self.multitarget_steps.flush()

    def close(self) -> None:
        for writer in self.csv.values():
            writer.close()
        if self.tensorboard is not None:
            self.tensorboard.close()
        if not self.scenario_events.closed:
            self.scenario_events.flush()
            self.scenario_events.close()
        if not self.multitarget_steps.closed:
            self.multitarget_steps.flush()
            self.multitarget_steps.close()


def git_value(arguments: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments], check=True, capture_output=True, text=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip() or "unavailable"


def create_run_directory(config: dict[str, Any], root: str | Path = "runs") -> Path:
    """Create a collision-free timestamped experiment directory."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(root) / str(config["method"]) / f"{timestamp}_seed{config['seed']}"
    candidate = base
    suffix = 1
    while candidate.exists():
        candidate = Path(f"{base}_{suffix}")
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate.resolve()


def write_run_metadata(
    run_directory: Path,
    config: dict[str, Any],
    status: str,
    start_time: str,
    end_time: str | None = None,
    parent_checkpoint: str | None = None,
) -> None:
    """Write factual run provenance; never synthesize experiment results."""

    metadata = {
        "experiment_id": run_directory.name,
        "method": config["method"],
        "start_time": start_time,
        "end_time": end_time,
        "hostname": socket.gethostname(),
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "device": "cpu",
        "cpu_model": platform.processor() or "unavailable",
        "cpu_threads": int(config["cpu_threads"]),
        "git_branch": git_value(["branch", "--show-current"]),
        "git_commit": git_value(["rev-parse", "HEAD"]),
        "seed": int(config["seed"]),
        "training_status": status,
        "parent_checkpoint": parent_checkpoint,
    }
    (run_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not (run_directory / "git_info.txt").exists():
        (run_directory / "git_info.txt").write_text(
            f"branch={metadata['git_branch']}\ncommit={metadata['git_commit']}\n",
            encoding="utf-8",
        )
        (run_directory / "environment.txt").write_text(
            f"python={sys.version}\ntorch={torch.__version__}\n"
            f"platform={platform.platform()}\n\n{torch.__config__.show()}\n",
            encoding="utf-8",
        )
        (run_directory / "command.txt").write_text(
            shlex.join(sys.argv) + "\n", encoding="utf-8"
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
