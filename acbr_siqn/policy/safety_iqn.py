"""Safety-cost IQN with explicit upper-tail cost CVaR utilities."""

from __future__ import annotations

import math

import torch
from torch import nn


def sample_upper_tail_taus(
    batch_size: int,
    num_tau: int,
    beta: float,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample cost quantiles exactly as `beta + (1-beta) * U(0,1)`."""

    if batch_size <= 0 or num_tau <= 0:
        raise ValueError("batch_size and num_tau must be positive")
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    uniform = torch.rand(
        batch_size,
        num_tau,
        1,
        device=device,
        generator=generator,
    )
    return beta + (1.0 - beta) * uniform


def sample_lower_tail_taus(
    batch_size: int,
    num_tau: int,
    beta: float,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample the opposite lower tail for direction-regression tests only."""

    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    return (1.0 - beta) * torch.rand(
        batch_size,
        num_tau,
        1,
        device=device,
        generator=generator,
    )


def empirical_upper_tail_cvar(
    cost_samples: torch.Tensor, beta: float, dim: int = -1
) -> torch.Tensor:
    """Return the mean of the largest empirical `(1-beta)` cost mass."""

    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    if cost_samples.shape[dim] <= 0:
        raise ValueError("cost sample dimension must be non-empty")
    count = max(1, int(math.ceil((1.0 - beta) * cost_samples.shape[dim])))
    largest = torch.topk(cost_samples, k=count, dim=dim, largest=True).values
    return largest.mean(dim=dim)


def empirical_lower_tail_cvar(
    cost_samples: torch.Tensor, beta: float, dim: int = -1
) -> torch.Tensor:
    """Return the opposite lower-tail mean for explicit direction comparison."""

    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    if cost_samples.shape[dim] <= 0:
        raise ValueError("cost sample dimension must be non-empty")
    count = max(1, int(math.ceil((1.0 - beta) * cost_samples.shape[dim])))
    smallest = torch.topk(cost_samples, k=count, dim=dim, largest=False).values
    return smallest.mean(dim=dim)


def gather_action_quantiles(
    quantiles: torch.Tensor, actions: torch.Tensor
) -> torch.Tensor:
    """Gather `(batch, num_tau, actions)` into `(batch, num_tau, 1)`."""

    if quantiles.ndim != 3:
        raise ValueError("quantiles must have shape (batch, num_tau, actions)")
    actions = actions.to(device=quantiles.device, dtype=torch.long).reshape(-1, 1, 1)
    if actions.shape[0] != quantiles.shape[0]:
        raise ValueError("one action is required for every batch element")
    return quantiles.gather(2, actions.expand(-1, quantiles.shape[1], 1))


def quantile_huber_loss(
    predicted_quantiles: torch.Tensor,
    target_quantiles: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Pairwise quantile Huber loss for scalar safety-cost returns."""

    if kappa <= 0.0:
        raise ValueError("kappa must be positive")
    if predicted_quantiles.ndim != 3 or predicted_quantiles.shape[-1] != 1:
        raise ValueError("predicted quantiles must have shape (batch, num_tau, 1)")
    if target_quantiles.ndim != 3 or target_quantiles.shape[-1] != 1:
        raise ValueError("target quantiles must have shape (batch, num_target_tau, 1)")
    if taus.shape != predicted_quantiles.shape:
        raise ValueError("taus must match the predicted quantile shape")
    if predicted_quantiles.shape[0] != target_quantiles.shape[0]:
        raise ValueError("predicted and target batch sizes must match")

    td_error = target_quantiles.squeeze(-1).unsqueeze(1) - predicted_quantiles.squeeze(
        -1
    ).unsqueeze(2)
    absolute_error = td_error.abs()
    huber = torch.where(
        absolute_error <= kappa,
        0.5 * td_error.square(),
        kappa * (absolute_error - 0.5 * kappa),
    )
    indicator = (td_error.detach() < 0.0).to(predicted_quantiles.dtype)
    quantile_weights = (
        taus.squeeze(-1).unsqueeze(2) - indicator
    ).abs()
    loss = (quantile_weights * huber / kappa).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("quantile Huber loss is NaN or infinite")
    return loss


class SafetyCostIQN(nn.Module):
    """Estimate cumulative actual safety-cost distributions `Z_C(s,a;tau)`."""

    def __init__(
        self,
        scene_embedding_dimension: int,
        hidden_dimension: int,
        action_count: int,
        cosine_embedding_dimension: int,
        default_num_tau: int,
    ):
        super().__init__()
        dimensions = (
            scene_embedding_dimension,
            hidden_dimension,
            action_count,
            cosine_embedding_dimension,
            default_num_tau,
        )
        if min(dimensions) <= 0:
            raise ValueError("safety-IQN dimensions must be positive")
        self.scene_embedding_dimension = int(scene_embedding_dimension)
        self.action_count = int(action_count)
        self.cosine_embedding_dimension = int(cosine_embedding_dimension)
        self.default_num_tau = int(default_num_tau)
        frequencies = torch.arange(
            cosine_embedding_dimension, dtype=torch.float32
        ).view(1, 1, -1)
        self.register_buffer("cosine_frequencies", frequencies * torch.pi)
        self.quantile_encoder = nn.Sequential(
            nn.Linear(cosine_embedding_dimension, scene_embedding_dimension),
            nn.ReLU(),
        )
        self.value_layers = nn.Sequential(
            nn.Linear(scene_embedding_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, action_count),
        )

    def _full_distribution_taus(
        self, batch_size: int, num_tau: int, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(batch_size, num_tau, 1, device=device)

    def forward(
        self,
        scene_embedding: torch.Tensor,
        num_tau: int | None = None,
        taus: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return quantiles `(batch, num_tau, actions)` and sampled taus."""

        if scene_embedding.ndim != 2:
            raise ValueError("scene embedding must have shape (batch, features)")
        if scene_embedding.shape[-1] != self.scene_embedding_dimension:
            raise ValueError("scene embedding has the wrong feature dimension")
        batch_size = scene_embedding.shape[0]
        if taus is None:
            count = self.default_num_tau if num_tau is None else int(num_tau)
            if count <= 0:
                raise ValueError("num_tau must be positive")
            taus = self._full_distribution_taus(
                batch_size, count, scene_embedding.device
            )
        else:
            if taus.ndim == 2:
                taus = taus.unsqueeze(-1)
            taus = taus.to(device=scene_embedding.device, dtype=scene_embedding.dtype)
            if taus.ndim != 3 or taus.shape[0] != batch_size or taus.shape[-1] != 1:
                raise ValueError("taus must have shape (batch, num_tau, 1)")
            if torch.any(taus < 0.0) or torch.any(taus > 1.0):
                raise ValueError("all taus must lie in [0, 1]")

        cosine = torch.cos(taus * self.cosine_frequencies.to(scene_embedding.dtype))
        quantile_features = self.quantile_encoder(cosine)
        combined = scene_embedding.unsqueeze(1) * quantile_features
        quantiles = self.value_layers(combined)
        if not torch.isfinite(quantiles).all():
            raise FloatingPointError("safety quantiles contain NaN or infinity")
        return quantiles, taus

    def upper_tail_quantiles(
        self,
        scene_embedding: torch.Tensor,
        beta: float,
        num_tau: int,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate only dangerous high-cost quantiles in `[beta, 1]`."""

        taus = sample_upper_tail_taus(
            scene_embedding.shape[0],
            num_tau,
            beta,
            device=scene_embedding.device,
            generator=generator,
        ).to(scene_embedding.dtype)
        return self.forward(scene_embedding, taus=taus)

    def upper_tail_cvar(
        self,
        scene_embedding: torch.Tensor,
        beta: float,
        num_tau: int,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-action upper-tail cost CVaR estimates and their taus."""

        quantiles, taus = self.upper_tail_quantiles(
            scene_embedding, beta, num_tau, generator
        )
        return quantiles.mean(dim=1), taus
