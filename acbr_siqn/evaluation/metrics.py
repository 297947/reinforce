"""Typed Phase 7 metric records and non-fabricating statistical summaries."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class MetricSummary:
    """Mean, sample standard deviation, and normal 95% confidence interval."""

    count: int
    mean: float
    standard_deviation: float
    confidence_interval_95: tuple[float, float]


@dataclass(frozen=True)
class EpisodeMetrics:
    """One completed episode spanning every required scientific metric group."""

    scenario_id: str
    behavior_partition: str
    seed: int
    oracle: bool
    collision: float
    domain_intrusion_steps: float
    dangerous_cpa_steps: float
    success: float
    navigation_return: float
    path_length: float
    episode_steps: float
    mean_colregs_violation_score: float
    mean_decision_time_ms: float
    p95_decision_time_ms: float
    selected_risk_percentile: float
    belief_brier_score: float | None = None
    belief_ece: float | None = None
    switch_detection_recall: float | None = None
    switch_detection_delay_steps: float | None = None
    trajectory_ade: float | None = None
    trajectory_fde: float | None = None

    def scalar_metrics(self) -> dict[str, float]:
        """Return namespaced finite scalars, omitting unavailable oracle metrics."""

        values: dict[str, float | None] = {
            "belief/brier": self.belief_brier_score,
            "belief/ece": self.belief_ece,
            "switch/recall": self.switch_detection_recall,
            "switch/delay_steps": self.switch_detection_delay_steps,
            "trajectory/ade": self.trajectory_ade,
            "trajectory/fde": self.trajectory_fde,
            "risk/selected_cvar_percentile": self.selected_risk_percentile,
            "collision/collision_rate": self.collision,
            "collision/domain_intrusion_steps": self.domain_intrusion_steps,
            "collision/dangerous_cpa_steps": self.dangerous_cpa_steps,
            "navigation/success_rate": self.success,
            "navigation/return": self.navigation_return,
            "navigation/path_length": self.path_length,
            "navigation/episode_steps": self.episode_steps,
            "colregs/mean_violation_score": self.mean_colregs_violation_score,
            "computation/mean_decision_time_ms": self.mean_decision_time_ms,
            "computation/p95_decision_time_ms": self.p95_decision_time_ms,
        }
        finite = {
            name: float(value)
            for name, value in values.items()
            if value is not None and np.isfinite(value)
        }
        if any(not np.isfinite(value) for value in finite.values()):
            raise FloatingPointError("episode metrics contain NaN or infinity")
        return finite


def summarize(values: Sequence[float]) -> MetricSummary:
    """Summarize actual finite observations; never synthesize missing samples."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("metric summary requires a non-empty finite vector")
    standard_deviation = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    half_width = 1.96 * standard_deviation / math.sqrt(array.size)
    mean = float(np.mean(array))
    return MetricSummary(
        count=int(array.size),
        mean=mean,
        standard_deviation=standard_deviation,
        confidence_interval_95=(mean - half_width, mean + half_width),
    )


@dataclass(frozen=True)
class EvaluationReport:
    """Self-describing aggregate with config, seeds, episodes, and checkpoint."""

    checkpoint_id: str
    resolved_config: dict[str, Any]
    seeds: tuple[int, ...]
    episode_count: int
    oracle: bool
    summaries: Mapping[str, MetricSummary]
    episodes: tuple[EpisodeMetrics, ...]

    @classmethod
    def from_episodes(
        cls,
        episodes: Sequence[EpisodeMetrics],
        checkpoint_id: str,
        resolved_config: dict[str, Any],
        oracle: bool,
    ) -> "EvaluationReport":
        """Aggregate only metrics actually present in completed episodes."""

        if not checkpoint_id:
            raise ValueError("evaluation report requires a checkpoint identifier")
        if not episodes:
            raise ValueError("evaluation report requires completed episodes")
        names = sorted(
            {
                name
                for episode in episodes
                for name in episode.scalar_metrics()
            }
        )
        summaries = {
            name: summarize(
                [
                    episode.scalar_metrics()[name]
                    for episode in episodes
                    if name in episode.scalar_metrics()
                ]
            )
            for name in names
        }
        return cls(
            checkpoint_id=str(checkpoint_id),
            resolved_config=copy.deepcopy(resolved_config),
            seeds=tuple(int(episode.seed) for episode in episodes),
            episode_count=len(episodes),
            oracle=bool(oracle),
            summaries=summaries,
            episodes=tuple(episodes),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""

        return {
            "checkpoint_id": self.checkpoint_id,
            "resolved_config": copy.deepcopy(self.resolved_config),
            "seeds": list(self.seeds),
            "episode_count": self.episode_count,
            "oracle": self.oracle,
            "summaries": {
                name: asdict(summary) for name, summary in self.summaries.items()
            },
            "episodes": [asdict(episode) for episode in self.episodes],
        }

    def save_json(self, path: str | Path) -> None:
        """Persist the self-describing report without changing metric values."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as stream:
            json.dump(self.to_dict(), stream, indent=2, sort_keys=True)


def trajectory_errors(
    predicted_positions: np.ndarray,
    true_positions: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return average and final displacement errors for aligned trajectories."""

    predicted = np.asarray(predicted_positions, dtype=np.float64)
    truth = np.asarray(true_positions, dtype=np.float64)
    if predicted.shape != truth.shape or predicted.ndim != 3 or predicted.shape[-1] != 2:
        raise ValueError("trajectory arrays must share shape (batch, horizon, 2)")
    valid = np.ones(predicted.shape[:2], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != predicted.shape[:2] or not valid.any():
        raise ValueError("trajectory mask must select at least one aligned point")
    errors = np.linalg.norm(predicted - truth, axis=2)
    ade = float(errors[valid].mean())
    final_errors = []
    for row in range(valid.shape[0]):
        indices = np.flatnonzero(valid[row])
        if indices.size:
            final_errors.append(errors[row, indices[-1]])
    return ade, float(np.mean(final_errors))


def risk_ranking_score(
    predicted_costs: Sequence[float], realized_costs: Sequence[float]
) -> float:
    """Return Spearman rank agreement for candidate-action risk ordering."""

    predicted = np.asarray(predicted_costs, dtype=np.float64)
    realized = np.asarray(realized_costs, dtype=np.float64)
    if predicted.shape != realized.shape or predicted.ndim != 1 or predicted.size < 2:
        raise ValueError("risk ranking requires aligned vectors with at least two actions")
    if not np.isfinite(predicted).all() or not np.isfinite(realized).all():
        raise ValueError("risk ranking inputs must be finite")
    if np.ptp(predicted) == 0.0 or np.ptp(realized) == 0.0:
        return 0.0
    predicted_ranks = np.argsort(np.argsort(predicted)).astype(np.float64)
    realized_ranks = np.argsort(np.argsort(realized)).astype(np.float64)
    if np.std(predicted_ranks) == 0.0 or np.std(realized_ranks) == 0.0:
        return 0.0
    return float(np.corrcoef(predicted_ranks, realized_ranks)[0, 1])
