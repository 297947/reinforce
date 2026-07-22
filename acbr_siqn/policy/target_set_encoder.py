"""Masked permutation-invariant target-vessel set encoder."""

from __future__ import annotations

import torch
from torch import nn


class TargetSetEncoder(nn.Module):
    """Encode every target with shared weights and attention-pool the valid set."""

    def __init__(
        self,
        target_feature_dimension: int,
        hidden_dimension: int,
        output_dimension: int,
    ):
        super().__init__()
        if min(target_feature_dimension, hidden_dimension, output_dimension) <= 0:
            raise ValueError("target-set encoder dimensions must be positive")
        self.target_feature_dimension = int(target_feature_dimension)
        self.output_dimension = int(output_dimension)
        self.target_encoder = nn.Sequential(
            nn.Linear(target_feature_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, output_dimension),
            nn.ReLU(),
        )
        self.attention_score = nn.Linear(output_dimension, 1, bias=False)

    def forward(self, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return `(batch, output_dimension)` and ignore all padded targets."""

        if targets.ndim != 3:
            raise ValueError("targets must have shape (batch, max_targets, features)")
        if targets.shape[-1] != self.target_feature_dimension:
            raise ValueError(
                f"target feature dimension is {targets.shape[-1]}, expected "
                f"{self.target_feature_dimension}"
            )
        if mask.shape != targets.shape[:2]:
            raise ValueError("target mask must have shape (batch, max_targets)")
        mask = mask.to(dtype=torch.bool, device=targets.device)
        encoded = self.target_encoder(targets)
        scores = self.attention_score(encoded).squeeze(-1)
        masked_scores = scores.masked_fill(~mask, -1.0e9)
        maximum = masked_scores.max(dim=1, keepdim=True).values
        unnormalized = torch.exp(masked_scores - maximum) * mask.to(encoded.dtype)
        weights = unnormalized / unnormalized.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
        return torch.sum(encoded * weights.unsqueeze(-1), dim=1)
