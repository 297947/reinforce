"""Scalar navigation task head and Double-DQN target selection helper."""

from __future__ import annotations

import torch
from torch import nn


class TaskDuelingDoubleDQN(nn.Module):
    """Dueling head that estimates one scalar navigation Q-value per action."""

    def __init__(
        self, scene_embedding_dimension: int, hidden_dimension: int, action_count: int
    ):
        super().__init__()
        if min(scene_embedding_dimension, hidden_dimension, action_count) <= 0:
            raise ValueError("task-head dimensions must be positive")
        self.action_count = int(action_count)
        self.value_stream = nn.Sequential(
            nn.Linear(scene_embedding_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(scene_embedding_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, action_count),
        )

    def forward(self, scene_embedding: torch.Tensor) -> torch.Tensor:
        """Return scalar `Q_R(s,a)` with shape `(batch, action_count)`."""

        if scene_embedding.ndim != 2:
            raise ValueError("scene embedding must have shape (batch, features)")
        value = self.value_stream(scene_embedding)
        advantage = self.advantage_stream(scene_embedding)
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
        if not torch.isfinite(q_values).all():
            raise FloatingPointError("task Q-values contain NaN or infinity")
        return q_values


def double_dqn_next_values(
    online_q_values: torch.Tensor, target_q_values: torch.Tensor
) -> torch.Tensor:
    """Select with online Q and evaluate the selected action with target Q."""

    if online_q_values.shape != target_q_values.shape or online_q_values.ndim != 2:
        raise ValueError("online and target Q tensors must share shape (batch, actions)")
    actions = online_q_values.argmax(dim=1, keepdim=True)
    return target_q_values.gather(1, actions)
