"""Candidate-action encounter features for Phase 6 target-mode transitions."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from acbr_siqn.belief.action_conditioned_transition import (
    CandidateEncounterFeatures,
)
from acbr_siqn.colregs.encounter_classifier import EncounterClassifier, EncounterType
from acbr_siqn.colregs.phase_machine import EncounterPhase
from acbr_siqn.colregs.responsibility import assign_ownship_responsibility
from acbr_siqn.environment.action_space import DiscreteManeuverSpace
from acbr_siqn.environment.contracts import SceneObservation
from acbr_siqn.environment.ego_vessel import wrap_angle
from acbr_siqn.environment.observation_builder import closest_point_of_approach
from acbr_siqn.risk.candidate_rollout import OwnshipTrajectory


class CandidateEncounterFeatureBuilder:
    """Build observable action-conditioned features using a CV encounter probe."""

    def __init__(self, config: dict[str, Any]):
        self.action_space = DiscreteManeuverSpace(config["action_space"])
        self.classifier = EncounterClassifier(config["colregs"])
        self.time_step = float(config["prediction"]["time_step_seconds"])
        self.emergency_distance = float(config["colregs"]["emergency_distance"])

    @staticmethod
    def _body_to_world(vector: np.ndarray, heading: float) -> np.ndarray:
        cosine = np.cos(heading)
        sine = np.sin(heading)
        rotation = np.array(
            [[cosine, -sine], [sine, cosine]], dtype=np.float64
        )
        return rotation @ np.asarray(vector, dtype=np.float64)

    @staticmethod
    def _world_to_body(vector: np.ndarray, heading: float) -> np.ndarray:
        cosine = np.cos(heading)
        sine = np.sin(heading)
        rotation = np.array(
            [[cosine, sine], [-sine, cosine]], dtype=np.float64
        )
        return rotation @ np.asarray(vector, dtype=np.float64)

    def build(
        self,
        observation: SceneObservation,
        ownship_trajectory: OwnshipTrajectory,
        phase_overrides: Mapping[str, EncounterPhase] | None = None,
        command_override: tuple[float, float] | None = None,
    ) -> dict[str, CandidateEncounterFeatures]:
        """Return the first step's record for one-step supervision adapters."""

        return {
            target_id: sequence[0]
            for target_id, sequence in self.build_sequence(
                observation,
                ownship_trajectory,
                phase_overrides=phase_overrides,
                command_override=command_override,
            ).items()
        }

    def build_sequence(
        self,
        observation: SceneObservation,
        ownship_trajectory: OwnshipTrajectory,
        phase_overrides: Mapping[str, EncounterPhase] | None = None,
        command_override: tuple[float, float] | None = None,
    ) -> dict[str, tuple[CandidateEncounterFeatures, ...]]:
        """Recompute F08 features for every target and prediction step."""

        action = self.action_space.decode(ownship_trajectory.action_index)
        own_position = np.asarray(observation.ownship[:2], dtype=np.float64)
        own_heading = float(observation.ownship[2])
        own_velocity = np.asarray(observation.ownship[4:6], dtype=np.float64)
        horizon_steps = int(ownship_trajectory.positions.shape[0])
        if horizon_steps <= 0:
            raise ValueError("candidate trajectory horizon cannot be empty")
        if command_override is None:
            speed_command = action.longitudinal_command
            yaw_rate_command = action.yaw_rate_command
        else:
            speed_command = float(command_override[0])
            yaw_rate_command = float(command_override[1])
            if not np.isfinite((speed_command, yaw_rate_command)).all():
                raise ValueError("candidate command override must be finite")
        result: dict[str, tuple[CandidateEncounterFeatures, ...]] = {}
        for target in observation.targets:
            target_position = own_position + self._body_to_world(
                np.asarray(target.relative_position), own_heading
            )
            target_velocity = own_velocity + self._body_to_world(
                np.asarray(target.relative_velocity), own_heading
            )
            target_heading = own_heading + float(target.heading_difference)
            step_features: list[CandidateEncounterFeatures] = []
            for step in range(horizon_steps):
                time = self.time_step * float(step + 1)
                predicted_target_position = target_position + time * target_velocity
                relative_position = (
                    predicted_target_position
                    - ownship_trajectory.positions[step]
                )
                relative_velocity = (
                    target_velocity - ownship_trajectory.velocities[step]
                )
                remaining_horizon = self.time_step * float(horizon_steps - step)
                dcpa, tcpa = closest_point_of_approach(
                    relative_position,
                    relative_velocity,
                    remaining_horizon,
                )
                relative_body = self._world_to_body(
                    relative_position, ownship_trajectory.headings[step]
                )
                assessment = self.classifier.classify(
                    target.target_id,
                    (float(relative_body[0]), float(relative_body[1])),
                    wrap_angle(
                        target_heading - ownship_trajectory.headings[step]
                    ),
                    dcpa,
                    tcpa,
                )
                responsibility = assign_ownship_responsibility(
                    assessment.encounter_type
                )
                if (
                    phase_overrides is not None
                    and target.target_id in phase_overrides
                ):
                    phase = phase_overrides[target.target_id]
                elif np.linalg.norm(relative_position) <= self.emergency_distance:
                    phase = EncounterPhase.EMERGENCY
                elif assessment.encounter_type is EncounterType.CLEAR:
                    phase = EncounterPhase.NO_RISK
                else:
                    phase = EncounterPhase.NORMAL_MANEUVER
                step_features.append(
                    CandidateEncounterFeatures(
                        target_id=target.target_id,
                        predicted_dcpa=dcpa,
                        predicted_tcpa=tcpa,
                        relative_bearing=float(
                            np.arctan2(relative_body[1], relative_body[0])
                        ),
                        encounter_type=assessment.encounter_type,
                        responsibility=responsibility,
                        phase=phase,
                        ownship_speed_command=speed_command,
                        ownship_yaw_rate_command=yaw_rate_command,
                        resolved_action_id=ownship_trajectory.action_index,
                    )
                )
            result[target.target_id] = tuple(step_features)
        return result
