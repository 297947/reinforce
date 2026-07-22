"""Versioned Phase 2 replay and actual-cost source tests."""

from __future__ import annotations

import pickle

import pytest
import torch

from acbr_siqn.training.replay_buffer import (
    REPLAY_BUFFER_VERSION,
    ReplayBuffer,
    ReplayVersionError,
    Transition,
)
from acbr_siqn.training.trainer import Phase2Trainer
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE2_CONFIG
from tests.helpers import collect_transitions


def test_replay_roundtrip_keeps_separate_reward_and_cost(tmp_path) -> None:
    config = load_config(PHASE2_CONFIG)
    _, transitions = collect_transitions(config, 4)
    replay = ReplayBuffer(capacity=16, batch_size=4, seed=9)
    for transition in transitions:
        replay.add(transition)
    destination = tmp_path / "replay.pkl"
    replay.save(destination)
    loaded = ReplayBuffer.load(destination)
    assert loaded.version == REPLAY_BUFFER_VERSION
    assert len(loaded) == 4
    sample = loaded.sample(4)
    assert sorted(item.navigation_reward for item in sample) == sorted(
        item.navigation_reward for item in transitions
    )
    assert sorted(item.actual_safety_cost for item in sample) == sorted(
        item.actual_safety_cost for item in transitions
    )


def test_incompatible_replay_version_raises_clear_error(tmp_path) -> None:
    path = tmp_path / "bad_replay.pkl"
    with path.open("wb") as stream:
        pickle.dump(
            {
                "version": REPLAY_BUFFER_VERSION + 1,
                "capacity": 4,
                "batch_size": 2,
                "seed": 1,
                "transitions": [],
            },
            stream,
        )
    with pytest.raises(ReplayVersionError):
        ReplayBuffer.load(path)


def test_predicted_risk_is_not_the_safety_bellman_immediate_cost() -> None:
    config = load_config(PHASE2_CONFIG)
    _, transitions = collect_transitions(config, 1)
    source = transitions[0]
    transition = Transition(
        observation=source.observation,
        action=source.action,
        navigation_reward=source.navigation_reward,
        actual_safety_cost=0.125,
        next_observation=source.next_observation,
        terminated=source.terminated,
        truncated=source.truncated,
        short_term_cvar=999.0,
        predicted_collision_probability=1.0,
    )
    immediate = Phase2Trainer.immediate_safety_costs([transition])
    assert torch.equal(immediate, torch.tensor([[0.125]]))
    assert float(immediate.item()) != transition.short_term_cvar


def test_non_environment_safety_cost_source_is_rejected() -> None:
    config = load_config(PHASE2_CONFIG)
    _, transitions = collect_transitions(config, 1)
    source = transitions[0]
    with pytest.raises(ValueError, match="predicted risk"):
        Transition(
            observation=source.observation,
            action=source.action,
            navigation_reward=source.navigation_reward,
            actual_safety_cost=0.5,
            next_observation=source.next_observation,
            terminated=False,
            truncated=False,
            safety_cost_source="predicted_short_horizon",
        )
