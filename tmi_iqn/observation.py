"""Fixed-size float32 scene tensorization with no CPA/TCPA inputs."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from acbr_siqn.environment.contracts import SceneObservation
from acbr_siqn.environment.observation_builder import Phase1Encounter


class SceneVectorizer:
    """Encode only current navigation and target-relative state for fair baselines."""

    BASE_TARGET_FEATURES = 10
    ENCOUNTER_CATEGORIES = tuple(item.value for item in Phase1Encounter)
    ENCOUNTER_FEATURES = len(ENCOUNTER_CATEGORIES)
    TARGET_FEATURES = BASE_TARGET_FEATURES + ENCOUNTER_FEATURES + 1
    STATIC_FEATURES = 4
    FIXED_FEATURES = 14

    def __init__(self, config: dict[str, Any]):
        self.max_targets = int(config["max_targets"])
        self.max_static = int(config["max_static_obstacles"])
        self.range = float(config["observation_range"])
        self.width = float(config["environment"]["width"])
        self.height = float(config["environment"]["height"])
        self.diagonal = float(np.hypot(self.width, self.height))
        self.max_speed = float(config["ownship"]["max_speed"])
        self.velocity_scale = max(2.0 * self.max_speed, 1e-6)
        self.state_dimension = (
            self.FIXED_FEATURES
            + self.max_static * self.STATIC_FEATURES
            + self.max_targets * self.TARGET_FEATURES
        )

    def encode(self, observation: SceneObservation) -> np.ndarray:
        """Return current scene state without history, TMI, DCPA, or TCPA values."""

        own = observation.ownship
        goal = observation.goal_relative
        fixed = np.asarray(
            [
                own[0] / self.width,
                own[1] / self.height,
                np.sin(own[2]),
                np.cos(own[2]),
                own[3] / self.max_speed,
                own[4] / self.velocity_scale,
                own[5] / self.velocity_scale,
                goal[0] / self.width,
                goal[1] / self.height,
                goal[2] / self.diagonal,
                np.sin(goal[3]),
                np.cos(goal[3]),
                observation.current_disturbance[0] / self.velocity_scale,
                observation.current_disturbance[1] / self.velocity_scale,
            ],
            dtype=np.float32,
        )
        static = np.zeros(
            (self.max_static, self.STATIC_FEATURES), dtype=np.float32
        )
        for index, obstacle in enumerate(
            observation.static_obstacles[: self.max_static]
        ):
            static[index] = (
                obstacle[0] / self.range,
                obstacle[1] / self.range,
                obstacle[2] / self.range,
                1.0,
            )
        targets = np.zeros(
            (self.max_targets, self.TARGET_FEATURES), dtype=np.float32
        )
        encounters = {item.target_id: item.encounter for item in observation.encounters}
        category_index = {
            category: index for index, category in enumerate(self.ENCOUNTER_CATEGORIES)
        }
        for index, target in enumerate(observation.targets[: self.max_targets]):
            base = (
                target.relative_position[0] / self.range,
                target.relative_position[1] / self.range,
                target.relative_velocity[0] / self.velocity_scale,
                target.relative_velocity[1] / self.velocity_scale,
                target.distance / self.range,
                np.sin(target.bearing),
                np.cos(target.bearing),
                np.sin(target.heading_difference),
                np.cos(target.heading_difference),
                target.speed / self.max_speed,
            )
            targets[index, : self.BASE_TARGET_FEATURES] = base
            encounter = encounters.get(target.target_id, Phase1Encounter.CLEAR.value)
            if encounter not in category_index:
                raise ValueError(
                    f"unknown encounter category {encounter!r} for target {target.target_id!r}"
                )
            targets[
                index, self.BASE_TARGET_FEATURES + category_index[encounter]
            ] = 1.0
            targets[index, -1] = 1.0
        vector = np.concatenate((fixed, static.ravel(), targets.ravel()))
        if vector.shape != (self.state_dimension,):
            raise AssertionError("scene vector has an unexpected dimension")
        if not np.isfinite(vector).all():
            raise FloatingPointError("scene vector contains NaN or infinity")
        return np.ascontiguousarray(vector, dtype=np.float32)

    def target_feature_slice(self, target_index: int) -> slice:
        """Return the flat feature slice for one padded target slot."""

        if not 0 <= target_index < self.max_targets:
            raise IndexError("target_index is outside the configured padded target set")
        start = self.FIXED_FEATURES + self.max_static * self.STATIC_FEATURES
        start += target_index * self.TARGET_FEATURES
        return slice(start, start + self.TARGET_FEATURES)

    @property
    def encounter_feature_slice(self) -> slice:
        """Return the per-target slice containing the encounter one-hot vector."""

        return slice(
            self.BASE_TARGET_FEATURES,
            self.BASE_TARGET_FEATURES + self.ENCOUNTER_FEATURES,
        )

    def batch(
        self,
        observations: Sequence[SceneObservation],
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Encode a sequence directly as one float32 tensor."""

        array = np.stack([self.encode(item) for item in observations], axis=0)
        return torch.from_numpy(array).to(device=device)
