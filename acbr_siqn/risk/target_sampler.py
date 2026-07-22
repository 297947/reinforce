"""Belief-conditioned stochastic target trajectory sampling with explicit CRN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
    CandidateEncounterFeatures,
)
from acbr_siqn.belief.future_mode_predictor import FutureModePredictor
from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverMode
from acbr_siqn.belief.mode_filters import symmetric_positive_definite
from acbr_siqn.environment.contracts import SceneObservation


@dataclass(frozen=True)
class CommonRandomNumbers:
    """Random variates shared even when candidate transition probabilities differ."""

    initial_mode_uniforms: np.ndarray
    transition_uniforms: np.ndarray
    initial_state_normals: np.ndarray
    process_normals: np.ndarray


@dataclass(frozen=True)
class TargetTrajectorySamples:
    """Stochastic target trajectories indexed by sample and horizon step."""

    target_id: str
    mode_indices: np.ndarray
    positions: np.ndarray
    headings: np.ndarray
    speeds: np.ndarray
    collision_radius: float


class TargetTrajectorySampler:
    """Sample future target modes and trajectories from observable beliefs."""

    PROCESS_RANDOM_DIMENSION = 6

    def __init__(
        self,
        config: dict[str, Any],
        action_conditioned_model: ActionConditionedTransitionResidual | None = None,
    ):
        prediction = config["prediction"]
        targets = config["target_vessels"]
        self.sample_count = int(prediction["trajectory_samples"])
        self.horizon_steps = int(prediction["horizon_steps"])
        self.dt = float(prediction["time_step_seconds"])
        self.position_noise_std = float(prediction["position_noise_std"])
        self.velocity_noise_std = float(prediction["velocity_noise_std"])
        self.unknown_acceleration_std = float(
            prediction["unknown_acceleration_std"]
        )
        self.unknown_yaw_rate_std = float(prediction["unknown_yaw_rate_std"])
        self.max_acceleration = float(targets["max_acceleration"])
        self.max_yaw_rate = float(targets["max_yaw_rate"])
        self.default_max_speed = float(targets["default_max_speed"])
        self.default_collision_radius = float(
            targets["default_collision_radius"]
        )
        self.target_config = {
            str(item["id"]): item for item in targets["vessels"]
        }
        self.mode_predictor = FutureModePredictor(
            config["belief"], action_conditioned_model=action_conditioned_model
        )
        self.covariance_floor = float(config["belief"]["covariance_floor"])

    def generate_common_random_numbers(
        self, target_count: int, rng: np.random.Generator
    ) -> CommonRandomNumbers:
        """Generate one target-randomness tensor independent of candidate action."""

        if target_count < 0:
            raise ValueError("target_count cannot be negative")
        return CommonRandomNumbers(
            initial_mode_uniforms=rng.random((target_count, self.sample_count)),
            transition_uniforms=rng.random(
                (
                    target_count,
                    self.sample_count,
                    max(0, self.horizon_steps - 1),
                )
            ),
            initial_state_normals=rng.standard_normal(
                (target_count, self.sample_count, 4)
            ),
            process_normals=rng.standard_normal(
                (
                    target_count,
                    self.sample_count,
                    self.horizon_steps,
                    self.PROCESS_RANDOM_DIMENSION,
                )
            ),
        )

    def _target_geometry(self, target_id: str) -> tuple[float, float]:
        source = self.target_config.get(target_id, {})
        maximum_speed = float(source.get("max_speed", self.default_max_speed))
        collision_radius = float(
            source.get("collision_radius", self.default_collision_radius)
        )
        return maximum_speed, collision_radius

    def _sample_one(
        self,
        target_index: int,
        belief: Any,
        latest_state: tuple[float, ...],
        random_numbers: CommonRandomNumbers,
        candidate_features: CandidateEncounterFeatures
        | Sequence[CandidateEncounterFeatures]
        | None = None,
    ) -> TargetTrajectorySamples:
        target_id = str(belief.target_id)
        mode_sequences = self.mode_predictor.sample_sequences(
            belief,
            self.sample_count,
            self.horizon_steps,
            initial_uniforms=random_numbers.initial_mode_uniforms[target_index],
            transition_uniforms=random_numbers.transition_uniforms[target_index],
            candidate_features=candidate_features,
        ).mode_indices
        covariance = symmetric_positive_definite(
            np.asarray(belief.state_covariance, dtype=np.float64),
            self.covariance_floor,
        )
        cholesky = np.linalg.cholesky(covariance)
        initial_states = np.asarray(belief.state_mean, dtype=np.float64)[None, :] + (
            random_numbers.initial_state_normals[target_index] @ cholesky.T
        )
        positions = np.empty(
            (self.sample_count, self.horizon_steps, 2), dtype=np.float64
        )
        headings = np.empty(
            (self.sample_count, self.horizon_steps), dtype=np.float64
        )
        speeds = np.empty(
            (self.sample_count, self.horizon_steps), dtype=np.float64
        )
        position = initial_states[:, :2]
        velocity = initial_states[:, 2:]
        fallback_heading = float(latest_state[2])
        heading = np.where(
            np.linalg.norm(velocity, axis=1) > 1.0e-9,
            np.arctan2(velocity[:, 1], velocity[:, 0]),
            fallback_heading,
        )
        maximum_speed, collision_radius = self._target_geometry(target_id)

        positive_acceleration = ALL_MODES.index(ManeuverMode.CA_POSITIVE)
        negative_acceleration = ALL_MODES.index(ManeuverMode.CA_NEGATIVE)
        left_turn = ALL_MODES.index(ManeuverMode.CT_LEFT)
        right_turn = ALL_MODES.index(ManeuverMode.CT_RIGHT)
        unknown = ALL_MODES.index(ManeuverMode.UNKNOWN)
        noise = random_numbers.process_normals[target_index]

        for step in range(self.horizon_steps):
            modes = mode_sequences[:, step]
            acceleration = np.zeros(self.sample_count, dtype=np.float64)
            yaw_rate = np.zeros(self.sample_count, dtype=np.float64)
            acceleration[modes == positive_acceleration] = self.max_acceleration
            acceleration[modes == negative_acceleration] = -self.max_acceleration
            yaw_rate[modes == left_turn] = self.max_yaw_rate
            yaw_rate[modes == right_turn] = -self.max_yaw_rate
            unknown_mask = modes == unknown
            acceleration[unknown_mask] = np.clip(
                noise[unknown_mask, step, 0] * self.unknown_acceleration_std,
                -self.max_acceleration,
                self.max_acceleration,
            )
            yaw_rate[unknown_mask] = np.clip(
                noise[unknown_mask, step, 1] * self.unknown_yaw_rate_std,
                -self.max_yaw_rate,
                self.max_yaw_rate,
            )

            old_velocity = velocity.copy()
            speed = np.clip(
                np.linalg.norm(old_velocity, axis=1) + acceleration * self.dt,
                0.0,
                maximum_speed,
            )
            heading = heading + yaw_rate * self.dt
            velocity = speed[:, None] * np.stack(
                (np.cos(heading), np.sin(heading)), axis=1
            )
            velocity += (
                noise[:, step, 2:4]
                * self.velocity_noise_std
                * np.sqrt(self.dt)
            )
            speed = np.clip(np.linalg.norm(velocity, axis=1), 0.0, maximum_speed)
            heading = np.where(
                speed > 1.0e-9,
                np.arctan2(velocity[:, 1], velocity[:, 0]),
                heading,
            )
            velocity = speed[:, None] * np.stack(
                (np.cos(heading), np.sin(heading)), axis=1
            )
            position = (
                position
                + 0.5 * (old_velocity + velocity) * self.dt
                + noise[:, step, 4:6] * self.position_noise_std
            )
            positions[:, step] = position
            headings[:, step] = heading
            speeds[:, step] = speed

        if not all(
            np.isfinite(values).all()
            for values in (mode_sequences, positions, headings, speeds)
        ):
            raise FloatingPointError("sampled target trajectory is not finite")
        return TargetTrajectorySamples(
            target_id=target_id,
            mode_indices=mode_sequences,
            positions=positions,
            headings=headings,
            speeds=speeds,
            collision_radius=collision_radius,
        )

    def sample_all(
        self,
        observation: SceneObservation,
        rng: np.random.Generator,
        random_numbers: CommonRandomNumbers | None = None,
        candidate_features_by_target: Mapping[
            str,
            CandidateEncounterFeatures | Sequence[CandidateEncounterFeatures],
        ]
        | None = None,
    ) -> tuple[dict[str, TargetTrajectorySamples], CommonRandomNumbers]:
        """Sample targets using explicit CRN and optional candidate features."""

        beliefs = {belief.target_id: belief for belief in observation.belief_summaries}
        histories = [
            history
            for history in observation.target_history
            if history.target_id in beliefs and history.states
        ]
        if len(histories) != len(observation.targets):
            raise ValueError(
                "Phase 4 requires one initialized belief/history per visible target"
            )
        if random_numbers is None:
            random_numbers = self.generate_common_random_numbers(
                len(histories), rng
            )
        if self.mode_predictor.action_conditioned:
            expected_target_ids = {history.target_id for history in histories}
            provided_target_ids = (
                set()
                if candidate_features_by_target is None
                else set(candidate_features_by_target)
            )
            if provided_target_ids != expected_target_ids:
                raise ValueError(
                    "action-conditioned sampling requires one candidate feature record per target"
                )
        samples = {
            history.target_id: self._sample_one(
                target_index,
                beliefs[history.target_id],
                history.states[-1],
                random_numbers,
                None
                if candidate_features_by_target is None
                else candidate_features_by_target[history.target_id],
            )
            for target_index, history in enumerate(histories)
        }
        return samples, random_numbers
