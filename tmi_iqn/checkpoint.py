"""Atomic, versioned TMI checkpoint save and restore."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tmi_iqn.agent import TMIQNAgent
from tmi_iqn.replay import REPLAY_VERSION, ReplayBuffer
from tmi_iqn.risk import TMIRiskTracker


CHECKPOINT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    agent: TMIQNAgent,
    replay: ReplayBuffer,
    risk_tracker: TMIRiskTracker,
    config: dict[str, Any],
    episode: int,
    global_step: int,
    epsilon: float,
    best_metrics: dict[str, float],
    scenario_generator: Any | None = None,
) -> None:
    """Atomically save model, optimizer, replay, RNG and progress state."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_architecture_version": agent.online.architecture_version,
        "replay_version": REPLAY_VERSION,
        "config": copy.deepcopy(config),
        "agent": agent.state_dict(),
        "replay": replay.state_dict(),
        "risk_tracker": risk_tracker.state_dict(),
        "episode": int(episode),
        "global_step": int(global_step),
        "epsilon": float(epsilon),
        "best_metrics": copy.deepcopy(best_metrics),
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "scenario_generator": (
            None if scenario_generator is None else scenario_generator.state_dict()
        ),
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_checkpoint(
    path: str | Path,
    agent: TMIQNAgent,
    replay: ReplayBuffer,
    risk_tracker: TMIRiskTracker,
) -> dict[str, Any]:
    """Restore a compatible checkpoint and all recorded RNG streams."""

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint root must be a mapping")
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("incompatible TMI checkpoint version")
    if payload.get("model_architecture_version") != agent.online.architecture_version:
        raise ValueError("incompatible TMI model architecture")
    if payload.get("replay_version") != REPLAY_VERSION:
        raise ValueError("incompatible TMI replay version")
    agent.load_state_dict(payload["agent"])
    replay.load_state_dict(payload["replay"])
    risk_tracker.load_state_dict(payload["risk_tracker"])
    random.setstate(payload["python_random_state"])
    np.random.set_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_random_state"])
    return payload
