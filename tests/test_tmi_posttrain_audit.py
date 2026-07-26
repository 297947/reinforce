from __future__ import annotations

import csv
import copy
from pathlib import Path

import numpy as np

from tmi_iqn.agent import TMIQNAgent
from tmi_iqn.posttrain_audit import _linear_slope, fixed_evaluation_scenarios
from tmi_iqn.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_fixed_evaluation_reconstruction_is_balanced_and_deterministic():
    config = load_config(ROOT / "configs" / "formal_500k.yaml")
    first = fixed_evaluation_scenarios(config)
    second = fixed_evaluation_scenarios(config)
    assert len(first) == 50
    assert [item.metadata.scenario_id for item in first] == [item.metadata.scenario_id for item in second]
    counts = {}
    for item in first:
        counts[item.metadata.scenario_family] = counts.get(item.metadata.scenario_family, 0) + 1
    assert sorted(counts.values()) == [8, 8, 8, 8, 9, 9]


def test_linear_slope_has_expected_sign():
    assert _linear_slope(np.asarray([1.0, 2.0, 3.0])) > 0.0
    assert _linear_slope(np.asarray([3.0, 2.0, 1.0])) < 0.0


def test_zero_epsilon_evaluation_does_not_advance_exploration_rng():
    config = load_config(ROOT / "configs" / "smoke_test.yaml")
    agent = TMIQNAgent(config, state_dimension=5, action_count=3)
    before = copy.deepcopy(agent.rng.bit_generator.state)
    agent.select_action(np.zeros(5, dtype=np.float32), alpha=1.0, epsilon=0.0)
    assert agent.rng.bit_generator.state == before
