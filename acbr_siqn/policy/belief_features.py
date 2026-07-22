"""Stable learned-policy features derived from maneuver beliefs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverBelief


class BeliefFeatureBuilder:
    """Encode uncertainty without exposing simulator behavior labels."""

    FEATURE_DIMENSION = 11
    SCHEMA_VERSION = 1

    def __init__(self, config: dict[str, Any]):
        if int(config["schema_version"]) != self.SCHEMA_VERSION:
            raise ValueError("unsupported learned belief feature schema")
        self.duration_scale = float(config["duration_scale"])
        self.position_uncertainty_scale = float(
            config["position_uncertainty_scale"]
        )
        self.velocity_uncertainty_scale = float(
            config["velocity_uncertainty_scale"]
        )
        if min(
            self.duration_scale,
            self.position_uncertainty_scale,
            self.velocity_uncertainty_scale,
        ) <= 0.0:
            raise ValueError("learned belief feature scales must be positive")

    def encode(self, belief: ManeuverBelief) -> np.ndarray:
        """Return six probabilities and five normalized uncertainty summaries."""

        probabilities = np.asarray(
            [belief.mode_probabilities[mode] for mode in ALL_MODES],
            dtype=np.float64,
        )
        covariance = np.asarray(belief.state_covariance, dtype=np.float64)
        if covariance.shape[0] < 4:
            raise ValueError(
                "learned belief features require at least (x, y, vx, vy) state"
            )
        position_trace = max(0.0, float(np.trace(covariance[:2, :2])))
        velocity_trace = max(0.0, float(np.trace(covariance[2:4, 2:4])))
        encoded = np.asarray(
            (
                *probabilities,
                float(belief.switch_probability),
                float(belief.mode_entropy) / math.log(len(ALL_MODES)),
                math.log1p(float(belief.mode_duration))
                / math.log1p(self.duration_scale),
                math.log1p(position_trace / self.position_uncertainty_scale),
                math.log1p(velocity_trace / self.velocity_uncertainty_scale),
            ),
            dtype=np.float32,
        )
        if encoded.shape != (self.FEATURE_DIMENSION,):
            raise RuntimeError("learned belief feature dimension is invalid")
        if not np.isfinite(encoded).all():
            raise FloatingPointError("learned belief features contain NaN or infinity")
        return encoded
