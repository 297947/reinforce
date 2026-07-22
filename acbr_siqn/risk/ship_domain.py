"""Asymmetric target-vessel domain and collision/static-obstacle costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AsymmetricShipDomain:
    """Elliptic quadrant domain with independent fore/aft/port/starboard radii."""

    fore: float
    aft: float
    port: float
    starboard: float

    def __post_init__(self) -> None:
        if min(self.fore, self.aft, self.port, self.starboard) <= 0.0:
            raise ValueError("all asymmetric ship-domain radii must be positive")

    def intrusion_severity(
        self,
        ownship_position: np.ndarray,
        target_position: np.ndarray,
        target_heading: float,
    ) -> float:
        """Return zero on/outside the domain and a bounded positive intrusion."""

        normalized_distance = self.normalized_distance(
            ownship_position, target_position, target_heading
        )
        return float(np.clip(1.0 - normalized_distance, 0.0, 1.0))

    @staticmethod
    def formal_local_coordinates(
        ownship_position: np.ndarray,
        target_position: np.ndarray,
        target_heading: float,
    ) -> np.ndarray:
        """Convert simulator world coordinates to F11's starboard-positive frame.

        The simulator uses a conventional counter-clockwise world/body frame,
        whose transverse body coordinate is positive toward port.  F11 defines
        its local transverse coordinate as positive toward starboard, so the
        transverse sign is converted exactly once at this module boundary.
        """

        relative_world = np.asarray(ownship_position, dtype=np.float64) - np.asarray(
            target_position, dtype=np.float64
        )
        cosine = np.cos(target_heading)
        sine = np.sin(target_heading)
        world_to_target = np.array(
            [[cosine, sine], [-sine, cosine]], dtype=np.float64
        )
        longitudinal, port_positive = world_to_target @ relative_world
        return np.asarray([longitudinal, -port_positive], dtype=np.float64)

    def normalized_distance(
        self,
        ownship_position: np.ndarray,
        target_position: np.ndarray,
        target_heading: float,
    ) -> float:
        """Return the F11 normalized asymmetric ship-domain distance."""

        longitudinal, starboard_positive = self.formal_local_coordinates(
            ownship_position, target_position, target_heading
        )
        longitudinal_radius = self.fore if longitudinal >= 0.0 else self.aft
        lateral_radius = (
            self.starboard if starboard_positive >= 0.0 else self.port
        )
        return float(
            np.sqrt(
                (longitudinal / longitudinal_radius) ** 2
                + (starboard_positive / lateral_radius) ** 2
            )
        )


def hull_collision_indicator(
    first_position: np.ndarray,
    first_radius: float,
    second_position: np.ndarray,
    second_radius: float,
) -> float:
    """Return one when circular hull approximations overlap."""

    if first_radius <= 0.0 or second_radius <= 0.0:
        raise ValueError("hull radii must be positive")
    separation = float(
        np.linalg.norm(
            np.asarray(first_position, dtype=np.float64)
            - np.asarray(second_position, dtype=np.float64)
        )
    )
    return float(separation <= first_radius + second_radius)


def static_obstacle_cost(
    ownship_position: np.ndarray,
    ownship_radius: float,
    obstacle_position: np.ndarray,
    obstacle_radius: float,
    safety_distance: float,
) -> float:
    """Return F14 squared proximity cost without its external weight."""

    if min(ownship_radius, obstacle_radius) <= 0.0 or safety_distance < 0.0:
        raise ValueError("static-obstacle geometry is invalid")
    if safety_distance <= 0.0:
        raise ValueError("static-obstacle safety distance must be positive")
    separation = float(
        np.linalg.norm(
            np.asarray(ownship_position, dtype=np.float64)
            - np.asarray(obstacle_position, dtype=np.float64)
        )
    )
    outside_threshold = ownship_radius + obstacle_radius + safety_distance
    if separation >= outside_threshold:
        return 0.0
    minimum_clearance = max(separation - ownship_radius - obstacle_radius, 0.0)
    severity = np.clip(1.0 - minimum_clearance / safety_distance, 0.0, 1.0)
    return float(severity**2)
