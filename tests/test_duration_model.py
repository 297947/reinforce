"""Duration-aware maneuver transition tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.belief.duration_model import DurationAwareTransitionModel
from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverMode
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE3_CONFIG


def test_duration_transition_matrix_is_nonnegative_and_row_stochastic() -> None:
    config = load_config(PHASE3_CONFIG)
    model = DurationAwareTransitionModel(config["belief"]["transition"])
    transition = model.matrix(np.arange(1, len(ALL_MODES) + 1))
    assert transition.shape == (len(ALL_MODES), len(ALL_MODES))
    assert np.isfinite(transition).all()
    assert np.all(transition >= 0.0)
    assert np.allclose(transition.sum(axis=1), 1.0)


def test_longer_mode_duration_reduces_one_step_flicker() -> None:
    config = load_config(PHASE3_CONFIG)
    model = DurationAwareTransitionModel(config["belief"]["transition"])
    short = model.matrix(np.ones(len(ALL_MODES)))
    durations = np.ones(len(ALL_MODES))
    cv_index = ALL_MODES.index(ManeuverMode.CV)
    durations[cv_index] = 20.0
    long = model.matrix(durations)
    assert long[cv_index, cv_index] > short[cv_index, cv_index]
    assert (1.0 - long[cv_index, cv_index]) < (
        1.0 - short[cv_index, cv_index]
    )
