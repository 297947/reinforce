"""Lightweight ownship rollouts for all configured candidate actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from acbr_siqn.environment.action_space import DiscreteManeuverSpace
from acbr_siqn.environment.contracts import SceneObservation
from acbr_siqn.environment.ego_vessel import wrap_angle


@dataclass(frozen=True)
class OwnshipTrajectory:
    """One deterministic candidate trajectory over the prediction horizon."""

    action_index: int
    positions: np.ndarray
    headings: np.ndarray
    speeds: np.ndarray
    velocities: np.ndarray


class CandidateOwnshipRollout:
    """Roll configured surge/yaw commands with lightweight environment dynamics."""

    def __init__(self, config: dict[str, Any]):
        self.action_space = DiscreteManeuverSpace(config["action_space"])
        self.integration_dt = float(config["environment"]["integration_dt"])
        self.integration_substeps = int(
            config["environment"]["integration_substeps"]
        )
        self.horizon_steps = int(config["prediction"]["horizon_steps"])
        self.max_speed = float(config["ownship"]["max_speed"])
        self.drag_coefficient = float(config["ownship"]["drag_coefficient"])
        self.max_longitudinal_delta = float(
            config["action_space"]["max_longitudinal_command_delta"]
        )
        self.max_yaw_delta = float(
            config["action_space"]["max_yaw_rate_command_delta"]
        )
        self.apply_rate_limits = bool(
            config["prediction"]["apply_command_rate_limits"]
        )

    @staticmethod
    def _world_current(observation: SceneObservation) -> np.ndarray:
        heading = float(observation.ownship[2])
        cosine = np.cos(heading)
        sine = np.sin(heading)
        body_to_world = np.array(
            [[cosine, -sine], [sine, cosine]], dtype=np.float64
        )
        return body_to_world @ np.asarray(
            observation.current_disturbance, dtype=np.float64
        )

    def rollout(
        self,
        observation: SceneObservation,
        action_index: int,
        current_longitudinal_command: float = 0.0,
        current_yaw_rate_command: float = 0.0,
    ) -> OwnshipTrajectory:
        """Roll one candidate request, held for the configured horizon."""

        action = self.action_space.decode(action_index)
        position = np.asarray(observation.ownship[:2], dtype=np.float64).copy()
        heading = float(observation.ownship[2])
        speed = float(observation.ownship[3])
        current = self._world_current(observation)
        longitudinal = float(current_longitudinal_command)
        yaw_rate = float(current_yaw_rate_command)
        positions = np.empty((self.horizon_steps, 2), dtype=np.float64)
        headings = np.empty(self.horizon_steps, dtype=np.float64)
        speeds = np.empty(self.horizon_steps, dtype=np.float64)
        velocities = np.empty((self.horizon_steps, 2), dtype=np.float64)

        for horizon_index in range(self.horizon_steps):
            if self.apply_rate_limits:
                longitudinal = float(
                    np.clip(
                        action.longitudinal_command,
                        longitudinal - self.max_longitudinal_delta,
                        longitudinal + self.max_longitudinal_delta,
                    )
                )
                yaw_rate = float(
                    np.clip(
                        action.yaw_rate_command,
                        yaw_rate - self.max_yaw_delta,
                        yaw_rate + self.max_yaw_delta,
                    )
                )
            else:
                longitudinal = action.longitudinal_command
                yaw_rate = action.yaw_rate_command

            for _ in range(self.integration_substeps):
                ground_velocity = speed * np.array(
                    [np.cos(heading), np.sin(heading)], dtype=np.float64
                ) + current
                position = position + ground_velocity * self.integration_dt
                speed += (
                    longitudinal - self.drag_coefficient * speed
                ) * self.integration_dt
                speed = float(np.clip(speed, 0.0, self.max_speed))
                heading = wrap_angle(heading + yaw_rate * self.integration_dt)
            ground_velocity = speed * np.array(
                [np.cos(heading), np.sin(heading)], dtype=np.float64
            ) + current
            positions[horizon_index] = position
            headings[horizon_index] = heading
            speeds[horizon_index] = speed
            velocities[horizon_index] = ground_velocity

        if not all(
            np.isfinite(values).all()
            for values in (positions, headings, speeds, velocities)
        ):
            raise FloatingPointError("candidate ownship rollout is not finite")
        return OwnshipTrajectory(
            action_index=int(action_index),
            positions=positions,
            headings=headings,
            speeds=speeds,
            velocities=velocities,
        )

    def rollout_all(
        self,
        observation: SceneObservation,
        current_longitudinal_command: float = 0.0,
        current_yaw_rate_command: float = 0.0,
    ) -> tuple[OwnshipTrajectory, ...]:
        """Roll exactly all fifteen configured candidate actions."""

        trajectories = tuple(
            self.rollout(
                observation,
                action.index,
                current_longitudinal_command,
                current_yaw_rate_command,
            )
            for action in self.action_space.actions
        )
        if len(trajectories) != 15:
            raise RuntimeError("Phase 4 must roll exactly fifteen candidate actions")
        return trajectories
