"""Structured scene observation construction through Phase 7."""

from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np

from acbr_siqn.environment.contracts import (
    EncounterObservation,
    SceneObservation,
    TargetHistory,
    TargetObservation,
)
from acbr_siqn.environment.ego_vessel import EgoVessel, wrap_angle
from acbr_siqn.environment.scenario_generator import StaticObstacle
from acbr_siqn.environment.target_vessel import TargetVessel


def world_to_body(vector: np.ndarray, heading: float) -> np.ndarray:
    """Rotate a world-frame two-vector into the vessel body frame."""

    cosine = np.cos(heading)
    sine = np.sin(heading)
    rotation = np.array([[cosine, sine], [-sine, cosine]], dtype=np.float64)
    return rotation @ np.asarray(vector, dtype=np.float64)


def closest_point_of_approach(
    relative_position: np.ndarray,
    relative_velocity: np.ndarray,
    horizon_seconds: float,
) -> tuple[float, float]:
    """Return finite constant-velocity DCPA and clipped TCPA."""

    relative_position = np.asarray(relative_position, dtype=np.float64)
    relative_velocity = np.asarray(relative_velocity, dtype=np.float64)
    velocity_squared = float(np.dot(relative_velocity, relative_velocity))
    if velocity_squared <= 1e-12:
        return float(np.linalg.norm(relative_position)), 0.0
    raw_tcpa = -float(np.dot(relative_position, relative_velocity)) / velocity_squared
    tcpa = float(np.clip(raw_tcpa, 0.0, horizon_seconds))
    dcpa = float(np.linalg.norm(relative_position + tcpa * relative_velocity))
    return dcpa, tcpa


class Phase1Encounter(str, Enum):
    """Observable COLREGs encounter categories exposed to policy adapters."""

    CLEAR = "CLEAR"
    HEAD_ON_RISK = "HEAD_ON_RISK"
    OVERTAKING_RISK = "OVERTAKING_RISK"
    STARBOARD_CROSSING_RISK = "STARBOARD_CROSSING_RISK"
    PORT_CROSSING_RISK = "PORT_CROSSING_RISK"


def classify_phase1_encounter(
    relative_body_position: np.ndarray,
    heading_difference: float,
    dcpa: float,
    tcpa: float,
    dangerous_dcpa: float,
    horizon_seconds: float,
) -> str:
    """Return a geometric diagnostic, not the future Phase 5 state machine."""

    if not (0.0 < tcpa <= horizon_seconds and dcpa <= dangerous_dcpa):
        return Phase1Encounter.CLEAR.value
    bearing = float(np.arctan2(relative_body_position[1], relative_body_position[0]))
    if abs(bearing) <= np.deg2rad(15.0) and abs(abs(heading_difference) - np.pi) <= np.deg2rad(35.0):
        return Phase1Encounter.HEAD_ON_RISK.value
    if abs(heading_difference) <= np.deg2rad(25.0) and relative_body_position[0] > 0.0:
        return Phase1Encounter.OVERTAKING_RISK.value
    if relative_body_position[1] < 0.0:
        return Phase1Encounter.STARBOARD_CROSSING_RISK.value
    return Phase1Encounter.PORT_CROSSING_RISK.value


class ObservationBuilder:
    """Build structured observations while withholding scripted behavior labels."""

    def __init__(self, observation_config: dict[str, Any], risk_config: dict[str, Any]):
        self.range = float(observation_config["range"])
        self.max_targets = int(observation_config["max_targets"])
        self.horizon_seconds = float(risk_config["cpa_horizon_seconds"])
        self.dangerous_dcpa = float(risk_config["dangerous_dcpa"])

    def build(
        self,
        ownship: EgoVessel,
        targets: list[TargetVessel],
        obstacles: tuple[StaticObstacle, ...],
        current: np.ndarray,
    ) -> SceneObservation:
        """Construct one immutable scene observation."""

        own_velocity = ownship.ground_velocity(current)
        ownship_state = (
            float(ownship.x),
            float(ownship.y),
            float(ownship.heading),
            float(ownship.speed),
            float(own_velocity[0]),
            float(own_velocity[1]),
        )
        goal_body = world_to_body(ownship.goal - ownship.position, ownship.heading)
        goal_distance = float(np.linalg.norm(goal_body))
        goal_bearing = float(np.arctan2(goal_body[1], goal_body[0]))
        goal_relative = (
            float(goal_body[0]),
            float(goal_body[1]),
            goal_distance,
            goal_bearing,
        )
        current_body = world_to_body(current, ownship.heading)

        static_observations: list[tuple[float, float, float]] = []
        for obstacle in obstacles:
            relative = np.array([obstacle.x - ownship.x, obstacle.y - ownship.y])
            if np.linalg.norm(relative) <= self.range + obstacle.radius:
                body = world_to_body(relative, ownship.heading)
                static_observations.append(
                    (float(body[0]), float(body[1]), float(obstacle.radius))
                )
        static_observations.sort(key=lambda item: item[0] ** 2 + item[1] ** 2)

        visible: list[tuple[float, TargetObservation, TargetHistory, EncounterObservation]] = []
        for target in targets:
            relative_position = target.position - ownship.position
            distance = float(np.linalg.norm(relative_position))
            if distance > self.range:
                continue
            target_velocity = target.ground_velocity(current)
            relative_velocity = target_velocity - own_velocity
            position_body = world_to_body(relative_position, ownship.heading)
            velocity_body = world_to_body(relative_velocity, ownship.heading)
            heading_difference = wrap_angle(target.heading - ownship.heading)
            bearing = float(np.arctan2(position_body[1], position_body[0]))
            dcpa, tcpa = closest_point_of_approach(
                relative_position, relative_velocity, self.horizon_seconds
            )
            encounter = classify_phase1_encounter(
                position_body,
                heading_difference,
                dcpa,
                tcpa,
                self.dangerous_dcpa,
                self.horizon_seconds,
            )
            target_observation = TargetObservation(
                target_id=target.target_id,
                relative_position=(float(position_body[0]), float(position_body[1])),
                relative_velocity=(float(velocity_body[0]), float(velocity_body[1])),
                distance=distance,
                bearing=bearing,
                heading_difference=heading_difference,
                speed=float(target.speed),
            )
            history = TargetHistory(target.target_id, tuple(target.history))
            encounter_observation = EncounterObservation(
                target.target_id, encounter, dcpa, tcpa
            )
            visible.append((distance, target_observation, history, encounter_observation))

        visible.sort(key=lambda item: (item[0], item[1].target_id))
        visible = visible[: self.max_targets]
        return SceneObservation(
            ownship=ownship_state,
            goal_relative=goal_relative,
            current_disturbance=(float(current_body[0]), float(current_body[1])),
            static_obstacles=tuple(static_observations),
            targets=tuple(item[1] for item in visible),
            target_history=tuple(item[2] for item in visible),
            encounters=tuple(item[3] for item in visible),
            belief_summaries=(),
        )
