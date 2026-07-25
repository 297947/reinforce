"""Profile the production Phase 7 decision/update path without changing semantics.

This harness wraps existing call boundaries only. It does not alter config, seeds,
random draws, candidate counts, horizons, or model parameters.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "pilot" / "small_pilot_v1.json"
DEFAULT_OUTPUT = ROOT / "artifacts" / "performance_profiling"


class Timer:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {}

    def wrap(self, name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(function)
        def timed(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.samples.setdefault(name, []).append(time.perf_counter() - started)

        return timed


def _install_wrappers(runner: Phase7TrainingRunner, timer: Timer) -> None:
    coordinator = runner.coordinator
    environment = runner.environment
    if coordinator is None or environment is None:
        raise RuntimeError("runner did not initialize production decision objects")
    for name, owner, attribute in (
        ("environment.step", environment, "step"),
        ("observation.construction", environment, "_observation"),
        ("belief.update", environment, "_update_beliefs"),
        ("candidate.action_generation", coordinator, "_candidate_actions"),
        ("action_conditioned.transition", coordinator, "_future_mode_predictor"),
        ("short_term.monte_carlo_risk", coordinator.short_term_evaluator, "evaluate_all"),
        ("long_term.safety_iqn_inference", coordinator.policy.safety_head, "upper_tail_cvar"),
        ("safety_gate", coordinator.gate, "select"),
        ("colregs.ranking", coordinator.rule_scorer, "score_candidate_contexts"),
    ):
        if hasattr(owner, attribute):
            setattr(owner, attribute, timer.wrap(name, getattr(owner, attribute)))

    # Public production update boundaries. The wrappers are observational only.
    original_add = runner.replay.add
    runner.replay.add = timer.wrap("replay.write", original_add)  # type: ignore[method-assign]
    original_sample = runner.replay.sample
    runner.replay.sample = timer.wrap("replay.sample", original_sample)  # type: ignore[method-assign]
    original_task = runner.trainer.update_task
    runner.trainer.update_task = timer.wrap("task.loss.backward", original_task)  # type: ignore[method-assign]
    original_safety = runner.trainer.update_safety
    runner.trainer.update_safety = timer.wrap("safety_iqn.loss.backward", original_safety)  # type: ignore[method-assign]
    original_save = runner.save
    runner.save = timer.wrap("checkpoint.save", original_save)  # type: ignore[method-assign]


def _summary(timer: Timer) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = sum(sum(values) for values in timer.samples.values())
    names = [
        "environment.step", "observation.construction", "belief.update",
        "candidate.action_generation", "action_conditioned.transition",
        "short_term.monte_carlo_risk", "long_term.safety_iqn_inference",
        "safety_gate", "colregs.ranking", "replay.write", "replay.sample",
        "task.loss.backward", "safety_iqn.loss.backward", "checkpoint.save",
        "cpu_gpu.transfer",
    ]
    for name in names:
        values = timer.samples.get(name, [])
        values = [float(item) for item in values]
        rows.append({
            "component": name,
            "total_seconds": sum(values),
            "call_count": len(values),
            "average_seconds": statistics.fmean(values) if values else 0.0,
            "p50_seconds": float(np.percentile(values, 50)) if values else 0.0,
            "p95_seconds": float(np.percentile(values, 95)) if values else 0.0,
            "share_of_instrumented_time": (sum(values) / total) if total else 0.0,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--updates", type=int, default=1)
    args = parser.parse_args()
    if args.steps <= 0 or args.updates < 0:
        raise ValueError("steps must be positive and updates must be non-negative")

    config = load_config(args.config)
    config["training"]["device"] = "cpu"
    timer = Timer()
    runner = Phase7TrainingRunner(config, device="cpu")
    _install_wrappers(runner, timer)
    started = time.perf_counter()
    runner.collect_steps(args.steps, epsilon=float(config["training"]["exploration_epsilon"]))
    if args.updates:
        runner.train_updates(args.updates)
    elapsed = time.perf_counter() - started
    rows = _summary(timer)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "profile_raw.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "PASS",
        "config": str(args.config),
        "steps": args.steps,
        "updates": args.updates,
        "wall_seconds": elapsed,
        "seed": int(config["training"]["seed"]),
        "device": "cpu",
        "python": sys.version,
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "numpy": np.__version__,
        "instrumented_components": rows,
        "semantic_guard": "wrappers only; no config, RNG, action, risk, or model mutation",
    }
    (args.output / "profile_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    ranked = sorted(rows, key=lambda row: row["total_seconds"], reverse=True)
    lines = [
        "# Phase B performance profiling",
        "",
        "Status: **PASS** (profiling completed; no optimization applied)",
        "",
        f"- Config: `{args.config}`",
        f"- Environment steps: `{args.steps}`; optimizer updates: `{args.updates}`",
        f"- Wall time: `{elapsed:.6f}` seconds",
        f"- Seed/device: `{config['training']['seed']}` / `cpu`",
        "",
        "| Component | Calls | Total (s) | Avg (s) | P50 (s) | P95 (s) | Share |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ranked:
        lines.append(f"| {row['component']} | {row['call_count']} | {row['total_seconds']:.6f} | {row['average_seconds']:.6f} | {row['p50_seconds']:.6f} | {row['p95_seconds']:.6f} | {row['share_of_instrumented_time']:.2%} |")
    lines += [
        "",
        "The component total is the sum of independently wrapped boundaries and is not a wall-clock decomposition; nested calls can overlap in this table.",
        "No formal Monte Carlo sample count, horizon, CVaR threshold, safety threshold, action mapping, residual artifact, or manifest was changed.",
    ]
    (args.output / "profile_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(args.output), "wall_seconds": elapsed}, indent=2))


if __name__ == "__main__":
    main()
