"""Phase 4 `G_H`, upper-tail CVaR, CRN, and Bellman-separation tests."""

from __future__ import annotations

import numpy as np
import torch

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.risk.cvar import upper_tail_cost_cvar
from acbr_siqn.risk.short_term_risk import ShortTermRiskEvaluator
from acbr_siqn.training.replay_buffer import Transition
from acbr_siqn.training.trainer import Phase2Trainer
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE4_CONFIG


def test_more_dangerous_samples_have_larger_short_term_upper_tail_cvar() -> None:
    benign = np.array([0.0, 0.0, 0.1, 0.2])
    dangerous = np.array([0.0, 1.0, 4.0, 10.0])
    assert upper_tail_cost_cvar(dangerous, beta=0.5) > upper_tail_cost_cvar(
        benign, beta=0.5
    )


def test_all_candidates_produce_reproducible_finite_risk_distributions() -> None:
    config = load_config(PHASE4_CONFIG)
    env = ACBREnv(config, seed=43)
    observation, _ = env.reset(seed=43)
    evaluator = ShortTermRiskEvaluator(config)
    first = evaluator.evaluate_all(observation, seed=77)
    second = evaluator.evaluate_all(observation, seed=77)
    assert len(first) == 15
    assert [item.action_index for item in first] == list(range(15))
    for left, right in zip(first, second):
        assert left.cost_samples.shape == (32,)
        assert np.array_equal(left.cost_samples, right.cost_samples)
        assert left.upper_tail_cvar == right.upper_tail_cvar
        assert left.predicted_collision_probability == right.predicted_collision_probability
        assert np.isfinite(left.cost_samples).all()
        assert np.all(left.cost_samples >= 0.0)
        assert 0.0 <= left.predicted_collision_probability <= 1.0


def test_asymmetric_encounter_produces_different_candidate_risk_rankings() -> None:
    config = load_config(PHASE4_CONFIG)
    env = ACBREnv(config, seed=43)
    observation, _ = env.reset(seed=43)
    estimates = ShortTermRiskEvaluator(config).evaluate_all(observation, seed=43)
    cvars = np.array([item.upper_tail_cvar for item in estimates])
    collision_probabilities = np.array(
        [item.predicted_collision_probability for item in estimates]
    )
    assert np.ptp(cvars) > 1.0e-6
    assert np.ptp(collision_probabilities) > 0.0


def test_predicted_GH_is_diagnostic_not_safety_bellman_cost() -> None:
    config = load_config(PHASE4_CONFIG)
    env = ACBREnv(config, seed=43)
    observation, _ = env.reset(seed=43)
    result = env.step(7)
    predicted = ShortTermRiskEvaluator(config).evaluate_all(
        observation, seed=43
    )[7]
    transition = Transition(
        observation=observation,
        action=7,
        navigation_reward=result.navigation_reward,
        actual_safety_cost=0.125,
        next_observation=result.observation,
        terminated=result.terminated,
        truncated=result.truncated,
        short_term_cvar=predicted.upper_tail_cvar,
        predicted_collision_probability=predicted.predicted_collision_probability,
    )
    immediate = Phase2Trainer.immediate_safety_costs([transition])
    assert torch.equal(immediate, torch.tensor([[0.125]]))
    assert float(immediate.item()) != transition.short_term_cvar
