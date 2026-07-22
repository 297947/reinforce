"""Public maneuver-mode and belief-summary contracts for Phase 3."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import numpy as np


class ManeuverMode(str, Enum):
    """Open-set maneuver modes used by every target-vessel filter."""

    CV = "CV"
    CA_POSITIVE = "CA_POSITIVE"
    CA_NEGATIVE = "CA_NEGATIVE"
    CT_LEFT = "CT_LEFT"
    CT_RIGHT = "CT_RIGHT"
    UNKNOWN = "UNKNOWN"


NOMINAL_MODES: tuple[ManeuverMode, ...] = (
    ManeuverMode.CV,
    ManeuverMode.CA_POSITIVE,
    ManeuverMode.CA_NEGATIVE,
    ManeuverMode.CT_LEFT,
    ManeuverMode.CT_RIGHT,
)
ALL_MODES: tuple[ManeuverMode, ...] = (*NOMINAL_MODES, ManeuverMode.UNKNOWN)
MODE_INDEX = {mode: index for index, mode in enumerate(ALL_MODES)}


@dataclass(frozen=True)
class ManeuverBelief:
    """Immutable-by-contract summary exposed for one observed target vessel."""

    target_id: str
    mode_probabilities: Mapping[ManeuverMode, float]
    unknown_probability: float
    switch_probability: float
    mode_entropy: float
    state_mean: tuple[float, ...]
    state_covariance: tuple[tuple[float, ...], ...]
    mode_duration: int

    def __post_init__(self) -> None:
        if set(self.mode_probabilities) != set(ALL_MODES):
            raise ValueError("mode_probabilities must contain exactly all six modes")
        probabilities = np.asarray(
            [self.mode_probabilities[mode] for mode in ALL_MODES],
            dtype=np.float64,
        )
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0.0):
            raise ValueError("mode probabilities must be finite and non-negative")
        if not np.isclose(probabilities.sum(), 1.0, atol=1.0e-8):
            raise ValueError("mode probabilities must sum to one")
        if not np.isclose(
            self.unknown_probability,
            self.mode_probabilities[ManeuverMode.UNKNOWN],
            atol=1.0e-10,
        ):
            raise ValueError("unknown_probability must match the UNKNOWN mode")
        scalars = (
            self.unknown_probability,
            self.switch_probability,
            self.mode_entropy,
        )
        if not np.isfinite(scalars).all():
            raise ValueError("belief scalar diagnostics must be finite")
        if not 0.0 <= self.switch_probability <= 1.0:
            raise ValueError("switch_probability must lie in [0, 1]")
        if self.mode_entropy < 0.0:
            raise ValueError("mode_entropy must be non-negative")
        if self.mode_duration < 1:
            raise ValueError("mode_duration must be at least one")

        mean = np.asarray(self.state_mean, dtype=np.float64)
        covariance = np.asarray(self.state_covariance, dtype=np.float64)
        if mean.ndim != 1 or covariance.shape != (mean.size, mean.size):
            raise ValueError("belief covariance must be square and match state_mean")
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError("belief state estimate must be finite")
        if not np.allclose(covariance, covariance.T, atol=1.0e-9):
            raise ValueError("belief covariance must be symmetric")
        if float(np.linalg.eigvalsh(covariance).min()) < -1.0e-9:
            raise ValueError("belief covariance must be positive semi-definite")

    @property
    def dominant_mode(self) -> ManeuverMode:
        """Return the maximum-posterior maneuver mode."""

        return max(ALL_MODES, key=lambda mode: self.mode_probabilities[mode])

    def feature_vector(self) -> tuple[float, ...]:
        """Return a stable numeric summary without any generator labels."""

        return (
            *(float(self.mode_probabilities[mode]) for mode in ALL_MODES),
            float(self.switch_probability),
            float(self.mode_entropy),
            float(self.mode_duration),
        )
