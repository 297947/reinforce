"""Measured CPU benchmark for environment, risk, inference, update, logging and render."""

from __future__ import annotations

import tempfile
import time
import ctypes
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from tmi_iqn.agent import build_agent
from tmi_iqn.config import make_environment_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.experiment import configure_cpu, seed_everything
from tmi_iqn.logging import BufferedCSV
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.replay import ReplayBuffer
from tmi_iqn.risk import TMIRiskTracker
from tmi_iqn.visualization import plot_trajectory


def cpu_system_info() -> dict[str, Any]:
    """Return factual Windows/portable CPU and memory information."""

    logical = int(os.cpu_count() or 1)
    physical = None
    if os.name == "nt":
        try:
            text = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            physical = int(text)
        except (OSError, ValueError, subprocess.SubprocessError):
            physical = None
    memory_bytes = None
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory_bytes = int(status.total_physical)
    return {
        "cpu_model": platform.processor() or "unavailable",
        "physical_cores": physical,
        "logical_cores": logical,
        "memory_bytes": memory_bytes,
    }


def _elapsed(callable_, repetitions: int) -> float:
    start = time.perf_counter()
    for _ in range(repetitions):
        callable_()
    return max(time.perf_counter() - start, 1e-12)


def benchmark_cpu(config: dict[str, Any], repetitions: int = 20) -> dict[str, Any]:
    """Run bounded measurements without changing training semantics."""

    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    backend = configure_cpu(config)
    seed_everything(int(config["seed"]))
    env = TMIEnv(make_environment_config(config), seed=int(config["seed"]))
    vectorizer = SceneVectorizer(config)
    tracker = TMIRiskTracker(config)
    observation, _ = env.reset(seed=int(config["seed"]))
    risk = tracker.evaluate(observation)
    state = vectorizer.encode(observation)
    agent = build_agent(config, vectorizer.state_dimension, env.action_size)

    def inference():
        agent.select_action(state, risk.alpha, 0.0)

    inference()
    inference_seconds = _elapsed(inference, repetitions)

    def risk_call():
        tracker.evaluate(observation, commit=False)

    risk_call()
    risk_seconds = _elapsed(risk_call, repetitions)

    step_count = 0
    step_start = time.perf_counter()
    while step_count < repetitions:
        result = env.step(env.action_space.neutral_index)
        step_count += 1
        if result.terminated or result.truncated:
            env.reset(seed=int(config["seed"]) + step_count)
    step_seconds = max(time.perf_counter() - step_start, 1e-12)

    replay = ReplayBuffer(
        max(int(config["replay_capacity"]), int(config["batch_size"]) * 2),
        vectorizer.state_dimension,
        int(config["seed"]),
    )
    rng = np.random.default_rng(int(config["seed"]))
    for index in range(max(int(config["batch_size"]) * 2, 16)):
        sample = rng.normal(size=vectorizer.state_dimension).astype(np.float32)
        next_sample = rng.normal(size=vectorizer.state_dimension).astype(np.float32)
        replay.add(sample, index % env.action_size, float(rng.normal()), next_sample, 0.5, 0.7, False)
    update_repetitions = max(1, min(repetitions, 10))
    agent.update(replay)
    update_seconds = _elapsed(lambda: agent.update(replay), update_repetitions)

    with tempfile.TemporaryDirectory(prefix="tmi_benchmark_") as temporary:
        writer = BufferedCSV(
            Path(temporary) / "log.csv", ("step", "value"), flush_interval=100
        )
        log_start = time.perf_counter()
        for index in range(repetitions):
            writer.write({"step": index, "value": float(index)})
        writer.flush()
        logging_seconds = max(time.perf_counter() - log_start, 1e-12)
        writer.close()
        trace = {
            "method": config["method"], "scenario": "cpu_benchmark", "seed": config["seed"],
            "maneuver_step": None, "goal": [45.0, 25.0], "safety_radius": config["d_safe"],
            "steps": [{"time": 0.0, "ownship_position": [5.0, 25.0], "ownship_heading": 0.0,
                       "ownship_speed": 1.0, "target_positions": {"ts": [15.0, 25.0]},
                       "target_headings": {"ts": np.pi}, "action": 7, "q": 1.0, "q_hat": 1.0,
                       "omega": 0.0, "omega_hat": 0.0, "m_q": 0.0, "m_omega": 0.0,
                       "m": 0.0, "c": 0.2, "h": 0.0, "risk": 0.2, "alpha": 0.82,
                       "minimum_distance": 10.0}],
            "metrics": {"success": 0.0, "collision": 0.0, "minimum_distance": 10.0,
                        "path_length": 0.0, "response_time": float("nan")},
        }
        render_start = time.perf_counter()
        plot_trajectory(trace, Path(temporary) / "render")
        render_seconds = max(time.perf_counter() - render_start, 1e-12)

    return {
        "device": "cpu",
        "system": cpu_system_info(),
        "backend": backend,
        "repetitions": repetitions,
        "environment_steps_per_second": step_count / step_seconds,
        "optimizer_updates_per_second": update_repetitions / update_seconds,
        "action_inference_milliseconds": 1000.0 * inference_seconds / repetitions,
        "risk_calculation_milliseconds": 1000.0 * risk_seconds / repetitions,
        "logging_milliseconds_per_row": 1000.0 * logging_seconds / repetitions,
        "rendering_milliseconds_per_frame": 1000.0 * render_seconds,
    }
