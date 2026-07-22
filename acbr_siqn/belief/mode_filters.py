"""Lightweight mode-conditioned kinematic filters and innovation likelihoods."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from acbr_siqn.belief.mode_definitions import ManeuverMode


STATE_DIMENSION = 4


def symmetric_positive_definite(
    matrix: np.ndarray, eigenvalue_floor: float
) -> np.ndarray:
    """Symmetrize a matrix and clip numerical negative eigenvalues."""

    symmetric = 0.5 * (
        np.asarray(matrix, dtype=np.float64)
        + np.asarray(matrix, dtype=np.float64).T
    )
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    clipped = np.maximum(eigenvalues, eigenvalue_floor)
    return (eigenvectors * clipped) @ eigenvectors.T


def gaussian_log_likelihood(
    innovation: np.ndarray,
    covariance: np.ndarray,
    covariance_floor: float = 1.0e-9,
) -> float:
    """Explicit multivariate Gaussian innovation log likelihood."""

    residual = np.asarray(innovation, dtype=np.float64).reshape(-1)
    stable = symmetric_positive_definite(covariance, covariance_floor)
    sign, log_determinant = np.linalg.slogdet(stable)
    if sign <= 0:
        raise FloatingPointError("Gaussian innovation covariance is not positive")
    mahalanobis = float(residual @ np.linalg.solve(stable, residual))
    value = -0.5 * (
        residual.size * math.log(2.0 * math.pi)
        + log_determinant
        + mahalanobis
    )
    if not math.isfinite(value):
        raise FloatingPointError("Gaussian innovation likelihood is not finite")
    return value


def student_t_log_likelihood(
    innovation: np.ndarray,
    scale: np.ndarray,
    degrees_of_freedom: float,
    covariance_floor: float = 1.0e-9,
) -> float:
    """Explicit heavy-tailed multivariate Student-t innovation log likelihood."""

    if degrees_of_freedom <= 0.0:
        raise ValueError("Student-t degrees_of_freedom must be positive")
    residual = np.asarray(innovation, dtype=np.float64).reshape(-1)
    stable = symmetric_positive_definite(scale, covariance_floor)
    sign, log_determinant = np.linalg.slogdet(stable)
    if sign <= 0:
        raise FloatingPointError("Student-t innovation scale is not positive")
    dimension = residual.size
    mahalanobis = float(residual @ np.linalg.solve(stable, residual))
    value = (
        math.lgamma((degrees_of_freedom + dimension) / 2.0)
        - math.lgamma(degrees_of_freedom / 2.0)
        - 0.5
        * (
            dimension * math.log(degrees_of_freedom * math.pi)
            + log_determinant
        )
        - 0.5
        * (degrees_of_freedom + dimension)
        * math.log1p(mahalanobis / degrees_of_freedom)
    )
    if not math.isfinite(value):
        raise FloatingPointError("Student-t innovation likelihood is not finite")
    return value


class KinematicModeFilter:
    """Four-state EKF-style filter for one nominal or UNKNOWN motion mode."""

    def __init__(self, mode: ManeuverMode, config: dict[str, Any]):
        self.mode = mode
        self.position_process_std = float(config["position_process_std"])
        self.velocity_process_std = float(config["velocity_process_std"])
        self.position_observation_std = float(config["position_observation_std"])
        self.velocity_observation_std = float(config["velocity_observation_std"])
        self.unknown_process_scale = float(config["unknown_process_scale"])
        self.covariance_floor = float(config["covariance_floor"])
        self.initial_covariance = float(config["initial_covariance"])
        self.state_mean = np.zeros(STATE_DIMENSION, dtype=np.float64)
        self.state_covariance = np.eye(STATE_DIMENSION, dtype=np.float64)
        self.initialized = False

    @property
    def observation_covariance(self) -> np.ndarray:
        return np.diag(
            [
                self.position_observation_std**2,
                self.position_observation_std**2,
                self.velocity_observation_std**2,
                self.velocity_observation_std**2,
            ]
        )

    def initialize(self, measurement: np.ndarray) -> None:
        """Initialize from observable world position and velocity."""

        measurement = np.asarray(measurement, dtype=np.float64)
        if measurement.shape != (STATE_DIMENSION,) or not np.isfinite(measurement).all():
            raise ValueError("kinematic measurement must be a finite four-vector")
        self.state_mean = measurement.copy()
        self.state_covariance = np.eye(STATE_DIMENSION) * self.initial_covariance
        self.initialized = True

    def predict(
        self,
        dt: float,
        acceleration_magnitude: float,
        turn_rate_magnitude: float,
        reference_heading: float,
    ) -> None:
        """Apply the configured mode dynamics and propagate covariance."""

        if not self.initialized:
            raise RuntimeError("mode filter must be initialized before prediction")
        acceleration = 0.0
        turn_rate = 0.0
        if self.mode is ManeuverMode.CA_POSITIVE:
            acceleration = acceleration_magnitude
        elif self.mode is ManeuverMode.CA_NEGATIVE:
            acceleration = -acceleration_magnitude
        elif self.mode is ManeuverMode.CT_LEFT:
            turn_rate = turn_rate_magnitude
        elif self.mode is ManeuverMode.CT_RIGHT:
            turn_rate = -turn_rate_magnitude

        angle = turn_rate * dt
        cosine = math.cos(angle)
        sine = math.sin(angle)
        rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
        old_velocity = self.state_mean[2:]
        speed = float(np.linalg.norm(old_velocity))
        if speed > 1.0e-9:
            direction = old_velocity / speed
        else:
            direction = np.array(
                [math.cos(reference_heading), math.sin(reference_heading)],
                dtype=np.float64,
            )
        accelerated_velocity = old_velocity + acceleration * direction * dt
        new_velocity = rotation @ accelerated_velocity
        new_position = self.state_mean[:2] + 0.5 * (
            old_velocity + new_velocity
        ) * dt
        self.state_mean = np.concatenate((new_position, new_velocity))

        jacobian = np.eye(STATE_DIMENSION, dtype=np.float64)
        jacobian[:2, 2:] = 0.5 * (np.eye(2) + rotation) * dt
        jacobian[2:, 2:] = rotation
        process_scale = (
            self.unknown_process_scale
            if self.mode is ManeuverMode.UNKNOWN
            else 1.0
        )
        process_covariance = np.diag(
            [
                (process_scale * self.position_process_std * dt) ** 2,
                (process_scale * self.position_process_std * dt) ** 2,
                (process_scale * self.velocity_process_std) ** 2,
                (process_scale * self.velocity_process_std) ** 2,
            ]
        )
        self.state_covariance = symmetric_positive_definite(
            jacobian @ self.state_covariance @ jacobian.T + process_covariance,
            self.covariance_floor,
        )

    def innovation(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return measurement residual and innovation covariance."""

        measurement = np.asarray(measurement, dtype=np.float64)
        if measurement.shape != (STATE_DIMENSION,):
            raise ValueError("kinematic measurement must be a four-vector")
        residual = measurement - self.state_mean
        covariance = symmetric_positive_definite(
            self.state_covariance + self.observation_covariance,
            self.covariance_floor,
        )
        return residual, covariance

    def update(self, measurement: np.ndarray) -> None:
        """Apply a numerically stable identity-observation Kalman update."""

        residual, innovation_covariance = self.innovation(measurement)
        gain = np.linalg.solve(
            innovation_covariance.T, self.state_covariance.T
        ).T
        self.state_mean = self.state_mean + gain @ residual
        identity = np.eye(STATE_DIMENSION, dtype=np.float64)
        residual_transform = identity - gain
        self.state_covariance = symmetric_positive_definite(
            residual_transform
            @ self.state_covariance
            @ residual_transform.T
            + gain @ self.observation_covariance @ gain.T,
            self.covariance_floor,
        )
