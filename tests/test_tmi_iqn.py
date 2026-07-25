from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tmi_iqn.agent import DQNAgent, TMIQNAgent, risk_sensitive_next_actions
from tmi_iqn.config import load_config
from tmi_iqn.model import (
    ReturnIQN,
    get_action_quantile_grid,
    sample_training_taus,
)
from tmi_iqn.replay import ReplayBuffer


ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_config(ROOT / "configs" / "smoke_test.yaml")


def test_training_taus_cover_full_interval_independent_of_alpha():
    generator = torch.Generator().manual_seed(9)
    taus = sample_training_taus(128, 64, generator=generator)
    assert float(taus.min()) < 0.02
    assert float(taus.max()) > 0.98


def test_action_quantiles_are_deterministic_midpoints_bounded_by_alpha():
    alpha = torch.tensor([0.2, 0.8])
    taus = get_action_quantile_grid(alpha, 4)
    expected = torch.tensor(
        [[[0.025], [0.075], [0.125], [0.175]], [[0.1], [0.3], [0.5], [0.7]]]
    )
    assert torch.allclose(taus, expected)
    assert torch.all(taus > 0.0)
    assert torch.all(taus < alpha.reshape(-1, 1, 1))


class AlphaSensitiveModel(ReturnIQN):
    def __init__(self):
        super().__init__(1, 2, 4, 4, 8)

    def forward(self, states: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
        first = taus
        second = torch.full_like(taus, 0.4)
        return torch.cat((first, second), dim=2)


def test_next_action_selection_uses_each_replayed_next_alpha():
    model = AlphaSensitiveModel()
    actions, taus = risk_sensitive_next_actions(
        model,
        torch.zeros(2, 1),
        torch.tensor([0.2, 1.0]),
        8,
    )
    assert actions.tolist() == [1, 0]
    assert float(taus[0].max()) < 0.2
    assert float(taus[1].max()) < 1.0


def test_replay_persists_alpha_and_next_alpha_in_contiguous_arrays():
    replay = ReplayBuffer(capacity=8, state_dimension=3, seed=4)
    replay.add(
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        2,
        1.5,
        np.array([2.0, 3.0, 4.0], dtype=np.float32),
        0.25,
        0.75,
        False,
    )
    batch = replay.sample(1)
    assert batch.alphas.tolist() == [0.25]
    assert batch.next_alphas.tolist() == [0.75]
    restored = ReplayBuffer(capacity=8, state_dimension=3, seed=5)
    restored.load_state_dict(replay.state_dict())
    restored_batch = restored.sample(1)
    assert restored_batch.alphas.tolist() == [0.25]
    assert restored_batch.next_alphas.tolist() == [0.75]


def test_one_cpu_iqn_update_uses_full_online_and_target_taus():
    settings = config()
    agent = TMIQNAgent(settings, state_dimension=5, action_count=3)
    replay = ReplayBuffer(16, 5, seed=3)
    rng = np.random.default_rng(5)
    for index in range(8):
        replay.add(
            rng.normal(size=5).astype(np.float32),
            index % 3,
            float(rng.normal()),
            rng.normal(size=5).astype(np.float32),
            0.2,
            0.3 if index % 2 else 0.9,
            bool(index == 7),
        )
    metrics = agent.update(replay)
    assert np.isfinite(metrics.loss)
    assert 0.0 <= metrics.training_tau_min <= metrics.training_tau_max <= 1.0
    assert 0.0 <= metrics.target_tau_min <= metrics.target_tau_max <= 1.0
    assert metrics.target_tau_max > 0.3


def test_unified_dqn_baseline_runs_one_double_dqn_update():
    settings = config()
    settings.update({"method": "dqn", "risk_variant": "risk_neutral"})
    agent = DQNAgent(settings, state_dimension=5, action_count=3)
    replay = ReplayBuffer(16, 5, seed=3)
    rng = np.random.default_rng(8)
    for index in range(8):
        replay.add(
            rng.normal(size=5).astype(np.float32), index % 3, float(rng.normal()),
            rng.normal(size=5).astype(np.float32), 1.0, 1.0, index == 7,
        )
    metrics = agent.update(replay)
    assert np.isfinite(metrics.loss)
    assert agent.update_step == 1
