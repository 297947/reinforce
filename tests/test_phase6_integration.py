"""Action-conditioned CRN sampling and Phase 6 CPU integration tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.risk.short_term_risk import ShortTermRiskEvaluator
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE6_CONFIG


def test_action_conditioned_all_candidate_risk_is_reproducible_on_cpu() -> None:
    config = load_config(PHASE6_CONFIG)
    env = ACBREnv(config, seed=61)
    observation, _ = env.reset(seed=61)
    evaluator = ShortTermRiskEvaluator(config)
    first = evaluator.evaluate_all(observation, seed=67)
    second = evaluator.evaluate_all(observation, seed=67)
    assert evaluator.action_conditioned_transition is True
    assert len(first) == 15
    for left, right in zip(first, second):
        assert np.array_equal(left.cost_samples, right.cost_samples)
        assert np.isfinite(left.cost_samples).all()
        assert np.isfinite(left.upper_tail_cvar)
        assert 0.0 <= left.predicted_collision_probability <= 1.0


def test_phase6_conditioned_predictor_requires_candidate_features() -> None:
    config = load_config(PHASE6_CONFIG)
    env = ACBREnv(config, seed=61)
    observation, _ = env.reset(seed=61)
    evaluator = ShortTermRiskEvaluator(config)
    sampler = evaluator.target_sampler
    random_numbers = sampler.generate_common_random_numbers(
        len(observation.targets), np.random.default_rng(7)
    )
    try:
        sampler.sample_all(
            observation,
            np.random.default_rng(7),
            random_numbers=random_numbers,
        )
    except ValueError as exc:
        assert "candidate feature" in str(exc)
    else:
        raise AssertionError("conditioned sampling accepted missing features")
