"""Gaussian nominal and Student-t UNKNOWN likelihood tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.belief.mode_definitions import ManeuverMode
from acbr_siqn.belief.mode_filters import (
    KinematicModeFilter,
    gaussian_log_likelihood,
    student_t_log_likelihood,
)
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE3_CONFIG


def test_unknown_student_t_likelihood_is_finite_and_heavier_tailed() -> None:
    innovation = np.array([12.0, -9.0, 7.0, -5.0])
    covariance = np.eye(4)
    gaussian = gaussian_log_likelihood(innovation, covariance)
    student = student_t_log_likelihood(
        innovation, covariance, degrees_of_freedom=3.0
    )
    assert np.isfinite(gaussian)
    assert np.isfinite(student)
    assert student > gaussian


def test_nominal_mode_filter_update_keeps_covariance_symmetric_psd() -> None:
    config = load_config(PHASE3_CONFIG)
    mode_filter = KinematicModeFilter(ManeuverMode.CT_LEFT, config["belief"])
    mode_filter.initialize(np.array([0.0, 0.0, 1.0, 0.0]))
    mode_filter.predict(0.5, 0.3, 0.35, reference_heading=0.0)
    innovation, covariance = mode_filter.innovation(
        np.array([0.5, 0.02, 0.99, 0.08])
    )
    assert np.isfinite(gaussian_log_likelihood(innovation, covariance))
    mode_filter.update(np.array([0.5, 0.02, 0.99, 0.08]))
    assert np.allclose(
        mode_filter.state_covariance, mode_filter.state_covariance.T, atol=1e-10
    )
    assert np.linalg.eigvalsh(mode_filter.state_covariance).min() >= 0.0
