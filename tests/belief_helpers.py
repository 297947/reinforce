"""Deterministic kinematic sequences for Phase 3 belief tests."""

from __future__ import annotations

import math

import numpy as np


def observed_state(
    position: np.ndarray, velocity: np.ndarray, heading: float
) -> tuple[float, float, float, float, float, float]:
    """Return the environment target-history state contract."""

    return (
        float(position[0]),
        float(position[1]),
        float(heading),
        float(np.linalg.norm(velocity)),
        float(velocity[0]),
        float(velocity[1]),
    )


def advance_constant_velocity(
    position: np.ndarray, velocity: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    return position + velocity * dt, velocity.copy()


def advance_constant_turn(
    position: np.ndarray,
    velocity: np.ndarray,
    heading: float,
    yaw_rate: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    angle = yaw_rate * dt
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle)],
            [math.sin(angle), math.cos(angle)],
        ],
        dtype=np.float64,
    )
    next_velocity = rotation @ velocity
    next_position = position + 0.5 * (velocity + next_velocity) * dt
    return next_position, next_velocity, heading + angle
