"""Phase 7 deterministic evaluation, metrics, calibration, and oracle tools."""

from acbr_siqn.evaluation.scenario_suite import (
    BehaviorFamilySplit,
    CanonicalScenarioSuite,
    ScenarioDefinition,
)
from acbr_siqn.evaluation.evaluator import ScenarioEvaluator
from acbr_siqn.evaluation.calibration import (
    CalibrationMetrics,
    SwitchDetectionMetrics,
    belief_calibration,
    binary_risk_calibration,
    switch_detection_metrics,
)
from acbr_siqn.evaluation.metrics import (
    EpisodeMetrics,
    EvaluationReport,
    MetricSummary,
    risk_ranking_score,
    trajectory_errors,
)
from acbr_siqn.evaluation.oracle import (
    OracleSnapshotProvider,
    OracleTargetState,
    apply_oracle_beliefs,
)

__all__ = [
    "BehaviorFamilySplit",
    "CalibrationMetrics",
    "CanonicalScenarioSuite",
    "EpisodeMetrics",
    "EvaluationReport",
    "MetricSummary",
    "OracleSnapshotProvider",
    "OracleTargetState",
    "ScenarioEvaluator",
    "ScenarioDefinition",
    "SwitchDetectionMetrics",
    "apply_oracle_beliefs",
    "belief_calibration",
    "binary_risk_calibration",
    "risk_ranking_score",
    "switch_detection_metrics",
    "trajectory_errors",
]
