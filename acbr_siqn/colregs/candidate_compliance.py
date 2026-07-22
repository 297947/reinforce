"""F29 sampled future COLREGs compliance conditioned on a candidate action."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from acbr_siqn.colregs.phase_machine import EncounterPhase
from acbr_siqn.colregs.responsibility import OwnshipResponsibility

if TYPE_CHECKING:
    from acbr_siqn.risk.candidate_rollout import OwnshipTrajectory
    from acbr_siqn.risk.target_sampler import TargetTrajectorySamples


@dataclass(frozen=True)
class CandidateComplianceEstimate:
    """Monte Carlo mean of the F29 per-trajectory compliance indicator."""

    target_id: str
    probability: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("candidate compliance probability must lie in [0, 1]")


class CandidateComplianceEvaluator:
    """Evaluate documented canonical COLREGs behavior on sampled trajectories.

    This is an explicit implementation of the otherwise abstract indicator in
    F29.  A target for which the candidate removes the predicted encounter has
    no remaining maneuver obligation.  In a persistent encounter, a target of
    a give-way ownship is expected to stand on, while a target of a stand-on or
    mutually responsible ownship is expected to make a timely starboard
    maneuver that increases separation.  Emergency samples must be resolving.
    """

    def __init__(self, config: dict[str, Any]):
        self.risk_distance = float(config["risk_dcpa"])
        self.yaw_threshold = float(config["compliance_yaw_threshold"])
        self.speed_threshold = float(
            config["candidate_compliance_speed_threshold"]
        )
        self.distance_margin = float(
            config["candidate_compliance_distance_margin"]
        )
        self.timely_fraction = float(
            config["candidate_compliance_timely_fraction"]
        )

    @staticmethod
    def _wrapped_delta(values: np.ndarray) -> np.ndarray:
        return np.arctan2(np.sin(values), np.cos(values))

    def _indicators(
        self,
        ownship: OwnshipTrajectory,
        target: TargetTrajectorySamples,
        responsibility: OwnshipResponsibility,
        phase: EncounterPhase,
    ) -> np.ndarray:
        target_positions = np.asarray(target.positions, dtype=np.float64)
        target_headings = np.asarray(target.headings, dtype=np.float64)
        target_speeds = np.asarray(target.speeds, dtype=np.float64)
        own_positions = np.asarray(ownship.positions, dtype=np.float64)
        if target_positions.ndim != 3 or target_positions.shape[2] != 2:
            raise ValueError("target positions must have shape [sample, step, 2]")
        sample_count, horizon_steps, _ = target_positions.shape
        if own_positions.shape != (horizon_steps, 2):
            raise ValueError("ownship and target horizons must match")
        if target_headings.shape != (sample_count, horizon_steps):
            raise ValueError("target headings must match sampled positions")
        if target_speeds.shape != (sample_count, horizon_steps):
            raise ValueError("target speeds must match sampled positions")
        if sample_count == 0 or horizon_steps == 0:
            raise ValueError("candidate compliance requires non-empty samples")

        if phase is EncounterPhase.NO_RISK or responsibility is OwnshipResponsibility.NONE:
            return np.ones(sample_count, dtype=bool)

        separation = np.linalg.norm(
            target_positions - own_positions[None, :, :], axis=2
        )
        timely_steps = max(1, int(np.ceil(horizon_steps * self.timely_fraction)))
        # Step zero is the first propagated state.  The remainder of the timely
        # prefix captures maneuver direction and onset within the action horizon.
        heading_change = self._wrapped_delta(
            target_headings - target_headings[:, :1]
        )
        early_starboard = np.min(
            heading_change[:, :timely_steps], axis=1
        ) <= -self.yaw_threshold
        course_stable = np.max(np.abs(heading_change), axis=1) <= self.yaw_threshold
        speed_stable = (
            np.max(np.abs(target_speeds - target_speeds[:, :1]), axis=1)
            <= self.speed_threshold
        )
        resolving = (
            separation[:, -1] >= separation[:, 0] + self.distance_margin
        )
        # A candidate that clears the risk distance by the timely deadline
        # removes the target's remaining maneuver obligation for that sample.
        post_response = separation[:, min(timely_steps, horizon_steps - 1) :]
        candidate_clears = np.min(post_response, axis=1) > self.risk_distance

        if phase is EncounterPhase.EMERGENCY:
            return resolving
        if responsibility is OwnshipResponsibility.GIVE_WAY:
            return candidate_clears | (course_stable & speed_stable)
        return candidate_clears | (early_starboard & resolving)

    def evaluate(
        self,
        ownship: OwnshipTrajectory,
        target: TargetTrajectorySamples,
        responsibility: OwnshipResponsibility,
        phase: EncounterPhase,
    ) -> float:
        """Return ``mean_l I_comp(X_i^(l,a), X_o^(a), resp, phase)``."""

        indicators = self._indicators(ownship, target, responsibility, phase)
        probability = float(np.mean(indicators.astype(np.float64)))
        if not np.isfinite(probability):
            raise FloatingPointError("candidate compliance probability is invalid")
        return probability

    def estimate(
        self,
        ownship: OwnshipTrajectory,
        target: TargetTrajectorySamples,
        responsibility: OwnshipResponsibility,
        phase: EncounterPhase,
    ) -> CandidateComplianceEstimate:
        """Return the typed F29 estimate for one target and candidate action."""

        return CandidateComplianceEstimate(
            target_id=target.target_id,
            probability=self.evaluate(ownship, target, responsibility, phase),
        )
