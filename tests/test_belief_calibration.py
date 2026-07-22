"""Deterministic Phase 3 belief calibration regression tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.belief.calibration import (
    multiclass_brier_score,
    top_label_expected_calibration_error,
)
from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverMode
from acbr_siqn.belief.open_set_filter import OpenSetManeuverFilter
from acbr_siqn.utils.config import load_config
from tests.belief_helpers import advance_constant_velocity, observed_state
from tests.conftest import PHASE3_CONFIG


def test_cv_evidence_improves_brier_score_over_initial_prior() -> None:
    config = load_config(PHASE3_CONFIG)
    mode_filter = OpenSetManeuverFilter(
        "calibration",
        config["belief"],
        decision_dt=0.5,
        nominal_acceleration=0.3,
        nominal_turn_rate=0.35,
    )
    position = np.array([0.0, 0.0])
    velocity = np.array([1.0, 0.0])
    beliefs = [mode_filter.update(observed_state(position, velocity, 0.0))]
    for _ in range(8):
        position, velocity = advance_constant_velocity(position, velocity, 0.5)
        beliefs.append(mode_filter.update(observed_state(position, velocity, 0.0)))
    probabilities = np.asarray(
        [
            [belief.mode_probabilities[mode] for mode in ALL_MODES]
            for belief in beliefs
        ]
    )
    labels = np.full(len(beliefs), ALL_MODES.index(ManeuverMode.CV))
    initial_score = multiclass_brier_score(probabilities[:1], labels[:1])
    settled_score = multiclass_brier_score(probabilities[-3:], labels[-3:])
    assert settled_score < initial_score
    assert np.isfinite(
        top_label_expected_calibration_error(probabilities, labels, bin_count=5)
    )
