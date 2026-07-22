"""Composite Phase 2 policy with one encoder shared by task and safety heads."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from acbr_siqn.policy.safety_iqn import SafetyCostIQN
from acbr_siqn.policy.shared_encoder import SceneTensorBatch, SceneTensorizer, SharedSceneEncoder
from acbr_siqn.policy.task_dueling_dqn import TaskDuelingDoubleDQN


class Phase2Policy(nn.Module):
    """Shared scene encoder with scalar task Q and safety-cost IQN heads."""

    NO_BELIEF_ARCHITECTURE_VERSION = 1
    BELIEF_ARCHITECTURE_VERSION = 2
    ARCHITECTURE_VERSION = BELIEF_ARCHITECTURE_VERSION

    def __init__(
        self,
        shared_encoder: SharedSceneEncoder,
        task_head: TaskDuelingDoubleDQN,
        safety_head: SafetyCostIQN,
        architecture_version: int = 1,
        observation_feature_schema_version: int = 1,
        target_feature_dimension: int = 8,
    ):
        super().__init__()
        self.shared_encoder = shared_encoder
        self.task_head = task_head
        self.safety_head = safety_head
        self.architecture_version = int(architecture_version)
        self.observation_feature_schema_version = int(
            observation_feature_schema_version
        )
        self.target_feature_dimension = int(target_feature_dimension)

    def encode(self, inputs: SceneTensorBatch) -> torch.Tensor:
        """Encode a tensorized structured observation batch once."""

        return self.shared_encoder(inputs)

    def task_values(self, inputs: SceneTensorBatch) -> torch.Tensor:
        """Return scalar navigation Q-values for all configured actions."""

        return self.task_head(self.encode(inputs))

    def safety_quantiles(
        self,
        inputs: SceneTensorBatch,
        num_tau: int | None = None,
        taus: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cumulative actual safety-cost quantiles for all actions."""

        return self.safety_head(self.encode(inputs), num_tau=num_tau, taus=taus)


def build_phase2_policy(
    config: dict[str, Any], tensorizer: SceneTensorizer
) -> Phase2Policy:
    """Build the Phase 2 architecture entirely from resolved configuration."""

    task_config = config["task_network"]
    encoder_config = task_config["shared_encoder"]
    safety_config = config["safety_iqn"]
    action_count = int(task_config["action_count"])
    scene_dimension = int(encoder_config["scene_embedding_dimension"])
    encoder = SharedSceneEncoder(
        fixed_feature_dimension=tensorizer.fixed_feature_dimension,
        fixed_hidden_dimension=int(encoder_config["fixed_hidden_dimension"]),
        target_feature_dimension=tensorizer.target_feature_dimension,
        target_hidden_dimension=int(encoder_config["target_hidden_dimension"]),
        target_embedding_dimension=int(
            encoder_config["target_embedding_dimension"]
        ),
        scene_embedding_dimension=scene_dimension,
    )
    task_head = TaskDuelingDoubleDQN(
        scene_embedding_dimension=scene_dimension,
        hidden_dimension=int(task_config["head_hidden_dimension"]),
        action_count=action_count,
    )
    safety_head = SafetyCostIQN(
        scene_embedding_dimension=scene_dimension,
        hidden_dimension=int(safety_config["hidden_dimension"]),
        action_count=action_count,
        cosine_embedding_dimension=int(
            safety_config["cosine_embedding_dimension"]
        ),
        default_num_tau=int(safety_config["default_num_tau"]),
    )
    return Phase2Policy(
        encoder,
        task_head,
        safety_head,
        architecture_version=(
            Phase2Policy.BELIEF_ARCHITECTURE_VERSION
            if tensorizer.learned_belief_features
            else Phase2Policy.NO_BELIEF_ARCHITECTURE_VERSION
        ),
        observation_feature_schema_version=(
            tensorizer.observation_feature_schema_version
        ),
        target_feature_dimension=tensorizer.target_feature_dimension,
    )
