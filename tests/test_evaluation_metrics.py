"""Phase 7 calibration, ranking, trajectory, and report contracts."""

from __future__ import annotations

import numpy as np

from acbr_siqn.evaluation.calibration import (
    belief_calibration,
    binary_risk_calibration,
    switch_detection_metrics,
)
from acbr_siqn.evaluation.metrics import (
    EpisodeMetrics,
    EvaluationReport,
    risk_ranking_score,
    summarize,
    trajectory_errors,
)


def _episode(seed: int, collision: float) -> EpisodeMetrics:
    return EpisodeMetrics(
        scenario_id="head_on",
        behavior_partition="train",
        seed=seed,
        oracle=True,
        collision=collision,
        domain_intrusion_steps=1.0,
        dangerous_cpa_steps=1.0,
        success=1.0 - collision,
        navigation_return=2.0,
        path_length=3.0,
        episode_steps=4.0,
        mean_colregs_violation_score=0.1,
        mean_decision_time_ms=2.0,
        p95_decision_time_ms=3.0,
        selected_risk_percentile=0.2,
        belief_brier_score=0.1,
        belief_ece=0.05,
        switch_detection_recall=1.0,
        switch_detection_delay_steps=1.0,
        trajectory_ade=0.2,
        trajectory_fde=0.3,
    )


def test_metric_report_contains_config_seed_count_std_ci_and_checkpoint() -> None:
    report = EvaluationReport.from_episodes(
        [_episode(1, 0.0), _episode(2, 1.0)],
        checkpoint_id="sha256:test",
        resolved_config={"mode": "test"},
        oracle=True,
    )
    collision = report.summaries["collision/collision_rate"]
    assert report.checkpoint_id == "sha256:test"
    assert report.seeds == (1, 2)
    assert report.episode_count == 2
    assert collision.count == 2
    assert collision.mean == 0.5
    assert collision.standard_deviation > 0.0
    assert len(collision.confidence_interval_95) == 2


def test_calibration_switch_trajectory_and_risk_ranking_are_finite() -> None:
    probabilities = np.array([[0.8, 0.2], [0.1, 0.9]])
    belief = belief_calibration(probabilities, [0, 1], bin_count=2)
    binary = binary_risk_calibration([0.1, 0.8], [0, 1], bin_count=2)
    switch = switch_detection_metrics([1], [0.1, 0.2, 0.9], 0.5, 2)
    predicted = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    truth = np.array([[[0.0, 0.0], [2.0, 0.0]]])
    ade, fde = trajectory_errors(predicted, truth)
    ranking = risk_ranking_score([0.0, 1.0, 2.0], [0.1, 1.1, 3.0])
    assert np.isfinite(
        [belief.brier_score, binary.expected_calibration_error, ade, fde, ranking]
    ).all()
    assert switch.recall == 1.0
    assert switch.mean_detection_delay == 1.0
    assert summarize([1.0]).standard_deviation == 0.0
