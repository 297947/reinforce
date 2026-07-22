"""Duration-aware base transition probabilities for maneuver modes."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverMode


class DurationAwareTransitionModel:
    """Construct `P(z[k+1] | z[k], duration)` without action conditioning."""

    def __init__(self, config: dict[str, Any]):
        self.nominal_stay_probability = float(
            config["nominal_stay_probability"]
        )
        self.unknown_stay_probability = float(
            config["unknown_stay_probability"]
        )
        self.duration_persistence_strength = float(
            config["duration_persistence_strength"]
        )
        self.duration_time_constant = float(config["duration_time_constant"])
        self.maximum_stay_probability = float(
            config["maximum_stay_probability"]
        )
        self.unknown_entry_weight = float(config["unknown_entry_weight"])
        self.probability_floor = float(config["probability_floor"])

    def _stay_probability(self, mode: ManeuverMode, duration: float) -> float:
        base = (
            self.unknown_stay_probability
            if mode is ManeuverMode.UNKNOWN
            else self.nominal_stay_probability
        )
        elapsed = max(0.0, float(duration) - 1.0)
        duration_bonus = self.duration_persistence_strength * (
            1.0 - np.exp(-elapsed / self.duration_time_constant)
        )
        return float(min(self.maximum_stay_probability, base + duration_bonus))

    def matrix(self, mode_durations: Sequence[float]) -> np.ndarray:
        """Return a finite row-stochastic transition matrix."""

        durations = np.asarray(mode_durations, dtype=np.float64)
        mode_count = len(ALL_MODES)
        if durations.shape != (mode_count,) or not np.isfinite(durations).all():
            raise ValueError("one finite duration is required for every maneuver mode")
        if np.any(durations < 1.0):
            raise ValueError("mode durations must be at least one")

        transition = np.zeros((mode_count, mode_count), dtype=np.float64)
        unknown_index = ALL_MODES.index(ManeuverMode.UNKNOWN)
        for source_index, source_mode in enumerate(ALL_MODES):
            stay = self._stay_probability(source_mode, durations[source_index])
            transition[source_index, source_index] = stay
            remaining = 1.0 - stay
            destination_weights = np.ones(mode_count, dtype=np.float64)
            destination_weights[source_index] = 0.0
            if source_mode is not ManeuverMode.UNKNOWN:
                destination_weights[unknown_index] = self.unknown_entry_weight
            destination_weights /= destination_weights.sum()
            transition[source_index] += remaining * destination_weights

        transition = np.maximum(transition, self.probability_floor)
        transition /= transition.sum(axis=1, keepdims=True)
        if not np.isfinite(transition).all():
            raise FloatingPointError("duration transition matrix is not finite")
        return transition
