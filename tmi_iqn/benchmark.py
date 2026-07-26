"""Measured CPU benchmark for environment, risk, inference, update, logging and render."""

from __future__ import annotations

import tempfile
import time
import ctypes
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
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


def _resource_snapshot() -> dict[str, float | int | None]:
    """Capture system CPU counters and physical-memory use without dependencies."""

    if os.name != "nt":
        return {"idle": None, "kernel": None, "user": None, "memory_used_bytes": None}

    class FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

    def value(item: FileTime) -> int:
        return (int(item.high) << 32) | int(item.low)

    idle = FileTime()
    kernel = FileTime()
    user = FileTime()
    ok = ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    )
    info = cpu_system_info()
    used = None
    if info["memory_bytes"] is not None:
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
            used = int(status.total_physical - status.available_physical)
    return {
        "idle": value(idle) if ok else None,
        "kernel": value(kernel) if ok else None,
        "user": value(user) if ok else None,
        "memory_used_bytes": used,
    }


def _resource_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    utilization = None
    if all(before.get(key) is not None and after.get(key) is not None for key in ("idle", "kernel", "user")):
        idle = int(after["idle"]) - int(before["idle"])
        total = (
            int(after["kernel"])
            - int(before["kernel"])
            + int(after["user"])
            - int(before["user"])
        )
        if total > 0:
            utilization = 100.0 * max(total - idle, 0) / total
    memory_values = [
        value
        for value in (before.get("memory_used_bytes"), after.get("memory_used_bytes"))
        if value is not None
    ]
    return {
        "system_cpu_utilization_percent": utilization,
        "system_memory_used_bytes_peak_sample": max(memory_values) if memory_values else None,
    }


def _evaluation_chunk(arguments) -> int:
    config, seeds, threads = arguments
    local = dict(config)
    local["cpu_threads"] = max(1, int(threads))
    configure_cpu(local)
    vectorizer = SceneVectorizer(local)
    prototype = TMIEnv(make_environment_config(local), seed=int(seeds[0]))
    agent = build_agent(local, vectorizer.state_dimension, prototype.action_size)
    completed = 0
    for seed in seeds:
        env = TMIEnv(make_environment_config(local), seed=int(seed))
        tracker = TMIRiskTracker(local)
        observation, _ = env.reset(seed=int(seed))
        risk = tracker.evaluate(observation)
        state = vectorizer.encode(observation)
        while True:
            action, _ = agent.select_action(state, risk.alpha, epsilon=0.0)
            result = env.step(action)
            observation = result.observation
            risk = tracker.evaluate(observation)
            state = vectorizer.encode(observation)
            if result.terminated or result.truncated:
                break
        completed += 1
    return completed


def benchmark_evaluation_workers(
    config: dict[str, Any], workers: int, episodes: int = 12
) -> dict[str, Any]:
    """Measure independent evaluation episodes with Windows-safe worker ownership."""

    if workers <= 0 or episodes <= 0:
        raise ValueError("workers and episodes must be positive")
    worker_count = min(int(workers), int(episodes))
    seeds = [int(config["seed"]) + 50000 + index for index in range(episodes)]
    chunks = [seeds[index::worker_count] for index in range(worker_count)]
    per_worker_threads = max(1, int(config["cpu_threads"]) // worker_count)
    before = _resource_snapshot()
    start = time.perf_counter()
    if worker_count == 1:
        completed = _evaluation_chunk((config, chunks[0], per_worker_threads))
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            completed = sum(
                executor.map(
                    _evaluation_chunk,
                    [
                        (config, chunk, per_worker_threads)
                        for chunk in chunks
                    ],
                )
            )
    elapsed = max(time.perf_counter() - start, 1e-12)
    after = _resource_snapshot()
    return {
        "evaluation_workers": worker_count,
        "episodes": completed,
        "wall_clock_seconds": elapsed,
        "evaluation_episodes_per_second": completed / elapsed,
        "torch_threads_per_worker": per_worker_threads,
        **_resource_delta(before, after),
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
    resources_before = _resource_snapshot()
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

    resources_after = _resource_snapshot()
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
        **_resource_delta(resources_before, resources_after),
    }
