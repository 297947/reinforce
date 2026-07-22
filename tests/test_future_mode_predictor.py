"""Duration-aware Phase 4 future mode-sequence tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.belief.future_mode_predictor import FutureModePredictor
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE4_CONFIG


def test_future_forecast_is_reproducible_and_permits_mode_changes() -> None:
    config = load_config(PHASE4_CONFIG)
    env = ACBREnv(config, seed=43)
    observation, _ = env.reset(seed=43)
    belief = observation.belief_summaries[0]
    predictor = FutureModePredictor(config["belief"])
    first = predictor.sample_sequences(
        belief,
        sample_count=256,
        horizon_steps=12,
        rng=np.random.default_rng(8),
    ).mode_indices
    second = predictor.sample_sequences(
        belief,
        sample_count=256,
        horizon_steps=12,
        rng=np.random.default_rng(8),
    ).mode_indices
    assert first.shape == (256, 12)
    assert np.array_equal(first, second)
    assert np.any(first[:, 1:] != first[:, :-1])


def test_phase4_mode_forecast_is_action_independent_by_configuration() -> None:
    config = load_config(PHASE4_CONFIG)
    assert config["belief"]["action_conditioned_transition"] is False
