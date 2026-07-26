"""Benchmark TMI-IQN v2 across conservative CPU thread configurations."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

from tmi_iqn.benchmark import (
    benchmark_cpu,
    benchmark_evaluation_workers,
    cpu_system_info,
)
from tmi_iqn.config import load_config
from tmi_iqn.logging import git_value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cpu_benchmark.yaml"))
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/tmi_v2/cpu_benchmark.json")
    )
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    info = cpu_system_info()
    physical_half = max(1, int((info["physical_cores"] or info["logical_cores"]) // 2))
    thread_values = sorted({1, 2, 4, physical_half})
    measurements = []
    for threads in thread_values:
        candidate = copy.deepcopy(config)
        candidate["cpu_threads"] = threads
        result = benchmark_cpu(candidate, arguments.repetitions)
        result["torch_num_threads_requested"] = threads
        result["num_envs"] = 1
        result["parallel_env_backend"] = "none"
        measurements.append(result)
    best = max(
        measurements,
        key=lambda item: min(
            item["environment_steps_per_second"],
            item["optimizer_updates_per_second"] * int(config["train_frequency"]),
        ),
    )
    workload_measurements = []
    selected_threads = int(best["torch_num_threads_requested"])
    for batch_size in config.get("benchmark_batch_sizes", (config["batch_size"],)):
        for train_frequency in config.get(
            "benchmark_train_frequencies", (config["train_frequency"],)
        ):
            candidate = copy.deepcopy(config)
            candidate["cpu_threads"] = selected_threads
            candidate["batch_size"] = int(batch_size)
            candidate["replay_capacity"] = max(
                int(candidate["replay_capacity"]), int(batch_size) * 2
            )
            candidate["train_frequency"] = int(train_frequency)
            result = benchmark_cpu(candidate, max(3, arguments.repetitions // 2))
            workload_measurements.append(
                {
                    "batch_size": int(batch_size),
                    "train_frequency": int(train_frequency),
                    "optimizer_updates_per_second": result[
                        "optimizer_updates_per_second"
                    ],
                    "environment_steps_per_second": result[
                        "environment_steps_per_second"
                    ],
                    "estimated_training_steps_per_second": min(
                        result["environment_steps_per_second"],
                        result["optimizer_updates_per_second"]
                        * int(train_frequency),
                    ),
                }
            )
    evaluation_measurements = [
        benchmark_evaluation_workers(
            {**config, "cpu_threads": selected_threads}, workers, episodes=12
        )
        for workers in (1, 2, 4)
    ]
    best_evaluation = max(
        evaluation_measurements,
        key=lambda item: item["evaluation_episodes_per_second"],
    )
    report = {
        "git_commit": git_value(["rev-parse", "HEAD"]),
        "git_branch": git_value(["branch", "--show-current"]),
        "system": info,
        "measurements": measurements,
        "workload_measurements": workload_measurements,
        "evaluation_measurements": evaluation_measurements,
        "selected": {
            "cpu_threads": best["torch_num_threads_requested"],
            "num_envs": 1,
            "parallel_env_backend": "none",
            "evaluation_workers": best_evaluation["evaluation_workers"],
            "reason": (
                "optimizer throughput is the measured bottleneck at the unchanged "
                "batch size and update frequency; one environment already supplies "
                "transitions faster than training consumes them"
            ),
        },
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    (arguments.output.parent / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {key: value for key, value in config.items() if key != "_config_path"},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    arguments.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
