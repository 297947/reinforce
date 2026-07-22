"""Scene tensorization and the shared Phase 2 scene encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from acbr_siqn.environment.contracts import SceneObservation
from acbr_siqn.policy.belief_features import BeliefFeatureBuilder
from acbr_siqn.policy.target_set_encoder import TargetSetEncoder


@dataclass(frozen=True)
class SceneTensorBatch:
    """Padded neural input while preserving a separate target mask."""

    fixed_features: torch.Tensor
    target_features: torch.Tensor
    target_mask: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.fixed_features.shape[0])

    def to(self, device: str | torch.device) -> "SceneTensorBatch":
        """Move every tensor to an explicit device."""

        return SceneTensorBatch(
            self.fixed_features.to(device),
            self.target_features.to(device),
            self.target_mask.to(device),
        )


class SceneTensorizer:
    """Convert structured Phase 1 observations into documented padded tensors."""

    OWN_GOAL_CURRENT_DIMENSION = 12
    STATIC_FEATURE_DIMENSION = 3
    TARGET_FEATURE_DIMENSION = 8
    BASE_TARGET_FEATURE_DIMENSION = 8

    def __init__(self, observation_config: dict[str, Any]):
        self.max_targets = int(observation_config["max_targets"])
        self.max_static_obstacles = int(observation_config["max_static_obstacles"])
        belief_config = observation_config.get("learned_belief_features", {})
        self.learned_belief_features = bool(belief_config.get("enabled", False))
        self.belief_feature_builder = (
            BeliefFeatureBuilder(belief_config)
            if self.learned_belief_features
            else None
        )
        self.target_feature_dimension = self.BASE_TARGET_FEATURE_DIMENSION + (
            BeliefFeatureBuilder.FEATURE_DIMENSION
            if self.learned_belief_features
            else 0
        )
        self.observation_feature_schema_version = (
            2 if self.learned_belief_features else 1
        )
        if self.max_targets <= 0 or self.max_static_obstacles <= 0:
            raise ValueError("observation padding limits must be positive")
        self.fixed_feature_dimension = (
            self.OWN_GOAL_CURRENT_DIMENSION
            + self.max_static_obstacles * self.STATIC_FEATURE_DIMENSION
        )

    def batch(
        self,
        observations: Sequence[SceneObservation],
        device: str | torch.device = "cpu",
    ) -> SceneTensorBatch:
        """Pad a non-empty observation sequence and return masks for targets."""

        if not observations:
            raise ValueError("cannot tensorize an empty observation batch")
        batch_size = len(observations)
        fixed = np.zeros(
            (batch_size, self.fixed_feature_dimension), dtype=np.float32
        )
        targets = np.zeros(
            (batch_size, self.max_targets, self.target_feature_dimension),
            dtype=np.float32,
        )
        mask = np.zeros((batch_size, self.max_targets), dtype=np.bool_)

        for batch_index, observation in enumerate(observations):
            belief_by_target = {}
            if self.learned_belief_features:
                for belief in observation.belief_summaries:
                    if belief.target_id in belief_by_target:
                        raise ValueError(
                            f"duplicate maneuver belief for target {belief.target_id!r}"
                        )
                    belief_by_target[belief.target_id] = belief
            base = (
                *observation.ownship,
                *observation.goal_relative,
                *observation.current_disturbance,
            )
            fixed[batch_index, : self.OWN_GOAL_CURRENT_DIMENSION] = np.asarray(
                base, dtype=np.float32
            )
            for obstacle_index, obstacle in enumerate(
                observation.static_obstacles[: self.max_static_obstacles]
            ):
                start = self.OWN_GOAL_CURRENT_DIMENSION + 3 * obstacle_index
                fixed[batch_index, start : start + 3] = obstacle
            for target_index, target in enumerate(
                observation.targets[: self.max_targets]
            ):
                kinematics = np.asarray(
                    (
                        *target.relative_position,
                        *target.relative_velocity,
                        target.distance,
                        target.bearing,
                        target.heading_difference,
                        target.speed,
                    ),
                    dtype=np.float32,
                )
                if self.learned_belief_features:
                    belief = belief_by_target.get(target.target_id)
                    if belief is None or self.belief_feature_builder is None:
                        raise ValueError(
                            f"missing maneuver belief for visible target {target.target_id!r}"
                        )
                    targets[batch_index, target_index] = np.concatenate(
                        (kinematics, self.belief_feature_builder.encode(belief))
                    )
                else:
                    targets[batch_index, target_index] = kinematics
                mask[batch_index, target_index] = True

        if not np.isfinite(fixed).all() or not np.isfinite(targets).all():
            raise FloatingPointError("tensorized observations contain NaN or infinity")
        return SceneTensorBatch(
            fixed_features=torch.as_tensor(fixed, device=device),
            target_features=torch.as_tensor(targets, device=device),
            target_mask=torch.as_tensor(mask, device=device),
        )


class SharedSceneEncoder(nn.Module):
    """Share scene features between task-value and safety-cost heads."""

    def __init__(
        self,
        fixed_feature_dimension: int,
        fixed_hidden_dimension: int,
        target_feature_dimension: int,
        target_hidden_dimension: int,
        target_embedding_dimension: int,
        scene_embedding_dimension: int,
    ):
        super().__init__()
        dimensions = (
            fixed_feature_dimension,
            fixed_hidden_dimension,
            target_feature_dimension,
            target_hidden_dimension,
            target_embedding_dimension,
            scene_embedding_dimension,
        )
        if min(dimensions) <= 0:
            raise ValueError("shared-encoder dimensions must be positive")
        self.scene_embedding_dimension = int(scene_embedding_dimension)
        self.fixed_encoder = nn.Sequential(
            nn.Linear(fixed_feature_dimension, fixed_hidden_dimension),
            nn.ReLU(),
        )
        self.target_encoder = TargetSetEncoder(
            target_feature_dimension,
            target_hidden_dimension,
            target_embedding_dimension,
        )
        self.fusion = nn.Sequential(
            nn.Linear(
                fixed_hidden_dimension + target_embedding_dimension,
                scene_embedding_dimension,
            ),
            nn.ReLU(),
        )

    def forward(self, inputs: SceneTensorBatch) -> torch.Tensor:
        """Return one shared scene embedding per observation."""

        if inputs.fixed_features.ndim != 2:
            raise ValueError("fixed features must have shape (batch, features)")
        fixed = self.fixed_encoder(inputs.fixed_features)
        targets = self.target_encoder(inputs.target_features, inputs.target_mask)
        embedding = self.fusion(torch.cat((fixed, targets), dim=-1))
        if not torch.isfinite(embedding).all():
            raise FloatingPointError("shared scene embedding contains NaN or infinity")
        return embedding
