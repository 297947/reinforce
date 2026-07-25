from __future__ import annotations

import csv
from pathlib import Path

import torch

from tmi_iqn.config import load_config
from tmi_iqn.experiment import TMIExperiment


ROOT = Path(__file__).resolve().parents[1]


def compact_config(episodes: int) -> dict:
    settings = load_config(ROOT / "configs" / "smoke_test.yaml")
    settings.update(
        {
            "num_episodes": episodes,
            "max_environment_steps": episodes * 4,
            "max_episodes": episodes,
            "max_steps_per_episode": 4,
            "eval_interval": 999,
            "eval_interval_steps": 999999,
            "checkpoint_interval": 1,
            "checkpoint_interval_steps": 4,
            "plot_interval": 999,
            "generate_plots": False,
            "tensorboard": False,
            "cpu_threads": 2,
        }
    )
    return settings


def test_cpu_training_checkpoint_resume_and_csv_append(tmp_path: Path):
    run = tmp_path / "run"
    first = TMIExperiment(compact_config(1), run_directory=run).train()
    checkpoint = run / "checkpoints" / "last.pt"
    assert first["status"] == "completed"
    assert first["episode"] == 1
    assert checkpoint.exists()

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    first_step = payload["global_step"]
    first_update = payload["agent"]["update_step"]
    first_epsilon = payload["epsilon"]
    assert "optimizer" in payload["agent"]
    assert "python_random_state" in payload
    assert payload["scenario_generator"] is not None
    assert payload["replay"]["arrays"]["alphas"].size > 0
    assert payload["replay"]["arrays"]["next_alphas"].size > 0

    second = TMIExperiment(
        compact_config(2), resume_checkpoint=checkpoint
    ).train()
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert second["episode"] == 2
    assert resumed["global_step"] > first_step
    assert resumed["agent"]["update_step"] > first_update
    assert resumed["epsilon"] <= first_epsilon

    with (run / "metrics" / "train_episodes.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["episode"]) for row in rows] == [1, 2]


def test_training_stops_at_exact_environment_step_budget(tmp_path: Path):
    config = compact_config(10)
    config["max_environment_steps"] = 5
    config["max_episodes"] = 10
    result = TMIExperiment(config, run_directory=tmp_path / "exact").train()
    assert result["global_step"] == 5
    assert result["status"] == "completed"
