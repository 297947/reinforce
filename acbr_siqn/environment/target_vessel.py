"""Target vessels controlled by independent behavior-policy instances."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from acbr_siqn.environment.ego_vessel import KinematicVessel
from acbr_siqn.environment.target_behaviors import (
    BehaviorCommand,
    BehaviorContext,
    TargetBehavior,
    create_target_behavior,
)


@dataclass
class TargetVessel(KinematicVessel):
    """One non-learned vessel with its own target behavior object."""

    target_id: str
    behavior: TargetBehavior
    max_acceleration: float
    max_yaw_rate: float
    history_length: int
    learned_controlled: bool = False
    history: deque[tuple[float, float, float, float, float, float]] = field(
        default_factory=deque
    )
    _last_behavior_command: BehaviorCommand = field(
        default_factory=lambda: BehaviorCommand(0.0, 0.0), repr=False
    )

    @classmethod
    def from_config(
        cls, shared_config: dict[str, Any], vessel_config: dict[str, Any]
    ) -> "TargetVessel":
        """Create a target and a unique behavior policy from config."""

        max_acceleration = float(shared_config["max_acceleration"])
        max_yaw_rate = float(shared_config["max_yaw_rate"])
        behavior = create_target_behavior(
            vessel_config["behavior"],
            max_acceleration,
            max_yaw_rate,
            vessel_config.get("behavior_parameters", {}),
        )
        vessel = cls(
            x=float(vessel_config["position"][0]),
            y=float(vessel_config["position"][1]),
            heading=float(vessel_config["heading"]),
            speed=float(vessel_config["speed"]),
            length=float(vessel_config.get("length", shared_config["default_length"])),
            width=float(vessel_config.get("width", shared_config["default_width"])),
            collision_radius=float(
                vessel_config.get(
                    "collision_radius", shared_config["default_collision_radius"]
                )
            ),
            max_speed=float(
                vessel_config.get("max_speed", shared_config["default_max_speed"])
            ),
            drag_coefficient=float(
                vessel_config.get(
                    "drag_coefficient", shared_config["default_drag_coefficient"]
                )
            ),
            target_id=str(vessel_config["id"]),
            behavior=behavior,
            max_acceleration=max_acceleration,
            max_yaw_rate=max_yaw_rate,
            history_length=int(shared_config["history_length"]),
        )
        vessel.history = deque(maxlen=vessel.history_length)
        return vessel

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    def record_history(self, current: np.ndarray) -> None:
        """Record an observable kinematic snapshot."""

        velocity = self.ground_velocity(current)
        self.history.append(
            (
                float(self.x),
                float(self.y),
                float(self.heading),
                float(self.speed),
                float(velocity[0]),
                float(velocity[1]),
            )
        )

    def step(
        self,
        context: BehaviorContext,
        current: np.ndarray,
        dt: float,
        substeps: int,
    ) -> None:
        """Query only this target's policy and advance its bounded dynamics."""

        command = self.behavior.command(context)
        acceleration = float(
            np.clip(command.acceleration, -self.max_acceleration, self.max_acceleration)
        )
        yaw_rate = float(np.clip(command.yaw_rate, -self.max_yaw_rate, self.max_yaw_rate))
        self._last_behavior_command = BehaviorCommand(acceleration, yaw_rate)
        self.integrate(acceleration, yaw_rate, current, dt, substeps)
        self.record_history(current)
