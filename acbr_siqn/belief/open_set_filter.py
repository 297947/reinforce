"""Open-set maneuver filter with log-space posterior and switch inference."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from acbr_siqn.belief.duration_model import DurationAwareTransitionModel
from acbr_siqn.belief.mode_definitions import (
    ALL_MODES,
    ManeuverBelief,
    ManeuverMode,
)
from acbr_siqn.belief.mode_filters import (
    KinematicModeFilter,
    gaussian_log_likelihood,
    student_t_log_likelihood,
    symmetric_positive_definite,
)


def _normalize_log_weights(log_weights: np.ndarray) -> np.ndarray:
    maximum = float(np.max(log_weights))
    weights = np.exp(log_weights - maximum)
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise FloatingPointError("maneuver posterior normalization failed")
    return weights / total


class OpenSetManeuverFilter:
    """Track one vessel with five Gaussian modes and one Student-t UNKNOWN."""

    def __init__(
        self,
        target_id: str,
        belief_config: dict[str, Any],
        decision_dt: float,
        nominal_acceleration: float,
        nominal_turn_rate: float,
    ):
        self.target_id = str(target_id)
        self.config = belief_config
        self.decision_dt = float(decision_dt)
        self.nominal_acceleration = float(nominal_acceleration)
        self.nominal_turn_rate = float(nominal_turn_rate)
        self.student_t_degrees_of_freedom = float(
            belief_config["student_t_degrees_of_freedom"]
        )
        self.covariance_floor = float(belief_config["covariance_floor"])
        self.transition_model = DurationAwareTransitionModel(
            belief_config["transition"]
        )
        self.filters = {
            mode: KinematicModeFilter(mode, belief_config) for mode in ALL_MODES
        }
        unknown_prior = float(belief_config["initial_unknown_probability"])
        nominal_prior = (1.0 - unknown_prior) / (len(ALL_MODES) - 1)
        self.mode_probabilities = np.asarray(
            [
                unknown_prior if mode is ManeuverMode.UNKNOWN else nominal_prior
                for mode in ALL_MODES
            ],
            dtype=np.float64,
        )
        self.mode_durations = np.ones(len(ALL_MODES), dtype=np.float64)
        self.last_heading = 0.0
        self.last_belief: ManeuverBelief | None = None

    @staticmethod
    def _measurement(observed_state: Sequence[float]) -> tuple[np.ndarray, float]:
        state = np.asarray(observed_state, dtype=np.float64)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError(
                "target observation must be (x, y, heading, speed, vx, vy)"
            )
        return state[[0, 1, 4, 5]], float(state[2])

    def _summarize(self, switch_probability: float) -> ManeuverBelief:
        means = np.stack(
            [self.filters[mode].state_mean for mode in ALL_MODES], axis=0
        )
        mixture_mean = np.sum(
            self.mode_probabilities[:, None] * means, axis=0
        )
        mixture_covariance = np.zeros((4, 4), dtype=np.float64)
        for index, mode in enumerate(ALL_MODES):
            difference = means[index] - mixture_mean
            mixture_covariance += self.mode_probabilities[index] * (
                self.filters[mode].state_covariance
                + np.outer(difference, difference)
            )
        mixture_covariance = symmetric_positive_definite(
            mixture_covariance, self.covariance_floor
        )
        entropy = -float(
            np.sum(
                self.mode_probabilities
                * np.log(np.maximum(self.mode_probabilities, 1.0e-300))
            )
        )
        dominant_index = int(np.argmax(self.mode_probabilities))
        probabilities = {
            mode: float(self.mode_probabilities[index])
            for index, mode in enumerate(ALL_MODES)
        }
        belief = ManeuverBelief(
            target_id=self.target_id,
            mode_probabilities=probabilities,
            unknown_probability=probabilities[ManeuverMode.UNKNOWN],
            switch_probability=float(np.clip(switch_probability, 0.0, 1.0)),
            mode_entropy=entropy,
            state_mean=tuple(float(value) for value in mixture_mean),
            state_covariance=tuple(
                tuple(float(value) for value in row)
                for row in mixture_covariance
            ),
            mode_duration=max(1, int(round(self.mode_durations[dominant_index]))),
        )
        self.last_belief = belief
        return belief

    def update(self, observed_state: Sequence[float]) -> ManeuverBelief:
        """Update from one observable world-frame kinematic snapshot."""

        measurement, heading = self._measurement(observed_state)
        if self.last_belief is None:
            for mode_filter in self.filters.values():
                mode_filter.initialize(measurement)
            self.last_heading = heading
            return self._summarize(switch_probability=0.0)

        transition = self.transition_model.matrix(self.mode_durations)
        log_likelihoods = np.empty(len(ALL_MODES), dtype=np.float64)
        for index, mode in enumerate(ALL_MODES):
            mode_filter = self.filters[mode]
            mode_filter.predict(
                self.decision_dt,
                self.nominal_acceleration,
                self.nominal_turn_rate,
                self.last_heading,
            )
            innovation, covariance = mode_filter.innovation(measurement)
            if mode is ManeuverMode.UNKNOWN:
                log_likelihoods[index] = student_t_log_likelihood(
                    innovation,
                    covariance,
                    self.student_t_degrees_of_freedom,
                    self.covariance_floor,
                )
            else:
                log_likelihoods[index] = gaussian_log_likelihood(
                    innovation, covariance, self.covariance_floor
                )

        log_joint = (
            np.log(np.maximum(self.mode_probabilities, 1.0e-300))[:, None]
            + np.log(np.maximum(transition, 1.0e-300))
            + log_likelihoods[None, :]
        )
        joint_posterior = _normalize_log_weights(log_joint).reshape(log_joint.shape)
        posterior = joint_posterior.sum(axis=0)
        switch_probability = float(
            joint_posterior[~np.eye(len(ALL_MODES), dtype=bool)].sum()
        )

        previous_durations = self.mode_durations.copy()
        updated_durations = np.ones_like(previous_durations)
        for index in range(len(ALL_MODES)):
            if posterior[index] > 0.0:
                conditional_stay = joint_posterior[index, index] / posterior[index]
                updated_durations[index] += (
                    conditional_stay * previous_durations[index]
                )
        self.mode_durations = updated_durations
        self.mode_probabilities = posterior / posterior.sum()
        for mode_filter in self.filters.values():
            mode_filter.update(measurement)
        self.last_heading = heading
        return self._summarize(switch_probability)


class MultiTargetBeliefTracker:
    """Own one independent open-set filter per observed target vessel."""

    def __init__(
        self,
        belief_config: dict[str, Any],
        decision_dt: float,
        nominal_acceleration: float,
        nominal_turn_rate: float,
    ):
        self.belief_config = belief_config
        self.decision_dt = float(decision_dt)
        self.nominal_acceleration = float(nominal_acceleration)
        self.nominal_turn_rate = float(nominal_turn_rate)
        self.filters: dict[str, OpenSetManeuverFilter] = {}
        self.last_update_step: dict[str, int] = {}

    def reset(self) -> None:
        self.filters.clear()
        self.last_update_step.clear()

    def update_histories(
        self, histories: Sequence[Any], time_index: int
    ) -> tuple[ManeuverBelief, ...]:
        """Update visible targets once per environment decision."""

        beliefs: list[ManeuverBelief] = []
        for history in histories:
            target_id = str(history.target_id)
            if not history.states:
                continue
            if target_id not in self.filters:
                self.filters[target_id] = OpenSetManeuverFilter(
                    target_id,
                    self.belief_config,
                    self.decision_dt,
                    self.nominal_acceleration,
                    self.nominal_turn_rate,
                )
            mode_filter = self.filters[target_id]
            if self.last_update_step.get(target_id) != int(time_index):
                belief = mode_filter.update(history.states[-1])
                self.last_update_step[target_id] = int(time_index)
            else:
                belief = mode_filter.last_belief
                if belief is None:
                    raise RuntimeError("belief filter has no state after initialization")
            beliefs.append(belief)
        return tuple(beliefs)
