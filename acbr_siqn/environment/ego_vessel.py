"""Lightweight Phase 1 ownship dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""

    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class KinematicVessel:
    """Surge/yaw-rate vessel used until a richer dynamics adapter is justified."""

    x: float
    y: float
    heading: float
    speed: float
    length: float
    width: float
    collision_radius: float
    max_speed: float
    drag_coefficient: float

    def water_relative_velocity(self) -> np.ndarray:
        """Return surge velocity in world coordinates."""

        return self.speed * np.array(
            [np.cos(self.heading), np.sin(self.heading)], dtype=np.float64
        )

    def ground_velocity(self, current: np.ndarray) -> np.ndarray:
        """Return velocity over ground, including current disturbance."""

        return self.water_relative_velocity() + np.asarray(current, dtype=np.float64)

    def integrate(
        self,
        longitudinal_command: float,
        yaw_rate_command: float,
        current: np.ndarray,
        dt: float,
        substeps: int,
    ) -> None:
        """Advance the lightweight dynamics for one decision interval."""

        for _ in range(substeps):
            velocity = self.ground_velocity(current)
            self.x += float(velocity[0] * dt)
            self.y += float(velocity[1] * dt)
            self.speed += (
                longitudinal_command - self.drag_coefficient * self.speed
            ) * dt
            self.speed = float(np.clip(self.speed, 0.0, self.max_speed))
            self.heading = wrap_angle(self.heading + yaw_rate_command * dt)


@dataclass
class EgoVessel(KinematicVessel):
    """The one and only vessel controlled by the learned policy."""

    goal_x: float
    goal_y: float
    goal_radius: float
    learned_controlled: bool = True

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "EgoVessel":
        """Construct the ownship from a validated configuration."""

        return cls(
            x=float(config["start"][0]),
            y=float(config["start"][1]),
            heading=float(config["heading"]),
            speed=float(config["speed"]),
            length=float(config["length"]),
            width=float(config["width"]),
            collision_radius=float(config["collision_radius"]),
            max_speed=float(config["max_speed"]),
            drag_coefficient=float(config["drag_coefficient"]),
            goal_x=float(config["goal"][0]),
            goal_y=float(config["goal"][1]),
            goal_radius=float(config["goal_radius"]),
        )

    @property
    def position(self) -> np.ndarray:
        """World position as a two-vector."""

        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def goal(self) -> np.ndarray:
        """World goal as a two-vector."""

        return np.array([self.goal_x, self.goal_y], dtype=np.float64)

    def distance_to_goal(self) -> float:
        """Euclidean distance from the ownship to its goal."""

        return float(np.linalg.norm(self.goal - self.position))

    def reached_goal(self) -> bool:
        """Whether the configured goal region has been reached."""

        return self.distance_to_goal() <= self.goal_radius
