"""Train or resume TMI-IQN and configured comparison methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.config import load_config, validate_config
from tmi_iqn.experiment import TMIExperiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tmi_iqn.yaml"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run-directory", type=Path)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--fast-dev-run", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    if arguments.cpu_threads is not None:
        config["cpu_threads"] = arguments.cpu_threads
    if arguments.fast_dev_run:
        config.update(
            {
                "num_episodes": 2,
                "max_environment_steps": 16,
                "max_episodes": 2,
                "max_steps_per_episode": 8,
                "batch_size": 4,
                "replay_capacity": min(int(config["replay_capacity"]), 64),
                "warmup_steps": 4,
                "train_frequency": 1,
                "gradient_steps": 1,
                "eval_interval": 1,
                "eval_interval_steps": 8,
                "eval_episodes": 1,
                "checkpoint_interval": 1,
                "checkpoint_interval_steps": 8,
                "plot_interval": 1,
                "tensorboard": False,
            }
        )
    validate_config(config)
    experiment = TMIExperiment(
        config,
        run_directory=arguments.run_directory,
        resume_checkpoint=arguments.resume,
    )
    print(json.dumps(experiment.train(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
