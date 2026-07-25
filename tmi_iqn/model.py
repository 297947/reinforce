"""Return-IQN with explicit full-distribution training and lower-tail action grids."""

from __future__ import annotations

import torch
from torch import nn


def sample_training_taus(
    batch_size: int,
    num_quantiles: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample IQN regression quantiles over the complete interval ``[0, 1]``."""

    if batch_size <= 0 or num_quantiles <= 0:
        raise ValueError("batch_size and num_quantiles must be positive")
    return torch.rand(
        batch_size,
        num_quantiles,
        1,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )


def get_action_quantile_grid(
    alpha: torch.Tensor,
    num_quantiles: int,
    base_grid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return deterministic midpoint taus in each state's ``[0, alpha]`` tail."""

    if num_quantiles <= 0:
        raise ValueError("num_quantiles must be positive")
    alpha = alpha.to(dtype=torch.float32).reshape(-1, 1, 1)
    if torch.any(alpha <= 0.0) or torch.any(alpha > 1.0):
        raise ValueError("alpha values must lie in (0, 1]")
    if base_grid is None:
        base_grid = (
            torch.arange(num_quantiles, device=alpha.device, dtype=torch.float32)
            + 0.5
        ) / float(num_quantiles)
    else:
        base_grid = base_grid.to(device=alpha.device, dtype=torch.float32)
        if base_grid.numel() != num_quantiles:
            raise ValueError("cached action grid has the wrong size")
    return alpha * base_grid.reshape(1, num_quantiles, 1)


def quantile_huber_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return standard pairwise IQN quantile Huber loss and absolute TD error."""

    if kappa <= 0.0:
        raise ValueError("kappa must be positive")
    if predicted.ndim != 3 or predicted.shape[-1] != 1:
        raise ValueError("predicted must have shape (batch, online_tau, 1)")
    if target.ndim != 3 or target.shape[-1] != 1:
        raise ValueError("target must have shape (batch, target_tau, 1)")
    if taus.shape != predicted.shape:
        raise ValueError("taus must match predicted quantiles")
    error = target.squeeze(-1).unsqueeze(1) - predicted.squeeze(-1).unsqueeze(2)
    absolute = error.abs()
    huber = torch.where(
        absolute <= kappa,
        0.5 * error.square(),
        kappa * (absolute - 0.5 * kappa),
    )
    indicator = (error.detach() < 0.0).to(predicted.dtype)
    weights = (taus.squeeze(-1).unsqueeze(2) - indicator).abs()
    loss = (weights * huber / kappa).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("quantile Huber loss is NaN or infinite")
    return loss, absolute.detach().mean()


class ReturnIQN(nn.Module):
    """Implicit quantile network for the complete navigation-return distribution."""

    # Version 2 adds per-target COLREGs encounter one-hot features.
    architecture_version = 2

    def __init__(
        self,
        state_dimension: int,
        action_count: int,
        hidden_dimension: int,
        cosine_embedding_dimension: int,
        max_action_quantiles: int,
    ):
        super().__init__()
        if min(
            state_dimension,
            action_count,
            hidden_dimension,
            cosine_embedding_dimension,
            max_action_quantiles,
        ) <= 0:
            raise ValueError("all IQN dimensions must be positive")
        self.state_dimension = int(state_dimension)
        self.action_count = int(action_count)
        self.hidden_dimension = int(hidden_dimension)
        self.cosine_embedding_dimension = int(cosine_embedding_dimension)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.ReLU(),
        )
        frequencies = torch.arange(
            cosine_embedding_dimension, dtype=torch.float32
        ).reshape(1, 1, -1)
        self.register_buffer("cosine_frequencies", frequencies * torch.pi)
        action_grid = (
            torch.arange(max_action_quantiles, dtype=torch.float32) + 0.5
        ) / float(max_action_quantiles)
        self.register_buffer("action_midpoint_grid", action_grid)
        self.quantile_encoder = nn.Sequential(
            nn.Linear(cosine_embedding_dimension, hidden_dimension),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, action_count),
        )

    def forward(
        self, states: torch.Tensor, taus: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate explicit quantiles with shape ``(batch, tau, action)``."""

        if states.ndim != 2 or states.shape[1] != self.state_dimension:
            raise ValueError("states have the wrong shape")
        if taus.ndim == 2:
            taus = taus.unsqueeze(-1)
        taus = taus.to(device=states.device, dtype=torch.float32)
        if taus.ndim != 3 or taus.shape[0] != states.shape[0] or taus.shape[2] != 1:
            raise ValueError("taus must have shape (batch, num_tau, 1)")
        if torch.any(taus < 0.0) or torch.any(taus > 1.0):
            raise ValueError("taus must lie in [0,1]")
        features = self.state_encoder(states.to(dtype=torch.float32))
        cosine = torch.cos(taus * self.cosine_frequencies)
        quantile_features = self.quantile_encoder(cosine)
        values = self.value_head(features.unsqueeze(1) * quantile_features)
        if not torch.isfinite(values).all():
            raise FloatingPointError("IQN output contains NaN or infinity")
        return values

    def action_taus(self, alpha: torch.Tensor, num_quantiles: int) -> torch.Tensor:
        """Use the cached midpoint grid for deterministic action evaluation."""

        if num_quantiles > self.action_midpoint_grid.numel():
            raise ValueError("num_quantiles exceeds the cached action grid")
        grid = self.action_midpoint_grid[:num_quantiles]
        if num_quantiles != self.action_midpoint_grid.numel():
            grid = (
                torch.arange(num_quantiles, device=alpha.device, dtype=torch.float32)
                + 0.5
            ) / float(num_quantiles)
        return get_action_quantile_grid(alpha, num_quantiles, grid)

    def action_values(
        self, states: torch.Tensor, alpha: torch.Tensor, num_quantiles: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Average fixed lower-tail return quantiles for every action."""

        taus = self.action_taus(alpha, num_quantiles)
        return self.forward(states, taus).mean(dim=1), taus


class DQNPolicy(nn.Module):
    """Same-size risk-neutral scalar baseline for unified experiments."""

    architecture_version = 2

    def __init__(self, state_dimension: int, action_count: int, hidden_dimension: int):
        super().__init__()
        self.state_dimension = int(state_dimension)
        self.action_count = int(action_count)
        self.network = nn.Sequential(
            nn.Linear(state_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, action_count),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.network(states.to(dtype=torch.float32))
