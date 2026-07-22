"""Bounded action-conditioned residuals for future maneuver transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acbr_siqn.belief.mode_definitions import ALL_MODES
from acbr_siqn.colregs.encounter_classifier import EncounterType
from acbr_siqn.colregs.phase_machine import EncounterPhase
from acbr_siqn.colregs.responsibility import OwnshipResponsibility


@dataclass(frozen=True)
class CandidateEncounterFeatures:
    """Observable candidate-action features for one ownship/target pair."""

    target_id: str
    predicted_dcpa: float
    predicted_tcpa: float
    relative_bearing: float
    encounter_type: EncounterType
    responsibility: OwnshipResponsibility
    phase: EncounterPhase
    ownship_speed_command: float
    ownship_yaw_rate_command: float
    resolved_action_id: int = 7

    def __post_init__(self) -> None:
        continuous = (
            self.predicted_dcpa,
            self.predicted_tcpa,
            self.relative_bearing,
            self.ownship_speed_command,
            self.ownship_yaw_rate_command,
        )
        if not self.target_id:
            raise ValueError("candidate feature target_id cannot be empty")
        if not np.isfinite(continuous).all():
            raise ValueError("candidate encounter features must be finite")
        if self.predicted_dcpa < 0.0 or self.predicted_tcpa < 0.0:
            raise ValueError("predicted DCPA and TCPA must be non-negative")
        if not isinstance(self.resolved_action_id, (int, np.integer)) or not (
            0 <= int(self.resolved_action_id) < 15
        ):
            raise ValueError("resolved_action_id must lie in [0, 15)")


class CandidateFeatureEncoder:
    """Normalize continuous values and one-hot encode COLREGs categories."""

    CONTINUOUS_DIMENSION = 5
    ACTION_COUNT = 15
    NORMALIZATION_VERSION = 1
    FEATURE_SCHEMA_VERSION = 2

    def __init__(self, config: dict[str, Any]):
        scales = config["feature_scales"]
        self.dcpa_scale = float(scales["dcpa"])
        self.tcpa_scale = float(scales["tcpa"])
        self.speed_command_scale = float(scales["speed_command"])
        self.yaw_rate_command_scale = float(scales["yaw_rate_command"])
        self.feature_clip = float(config["feature_clip"])
        self.encounter_types = tuple(EncounterType)
        self.responsibilities = tuple(OwnshipResponsibility)
        self.phases = tuple(EncounterPhase)
        self.dimension = (
            self.CONTINUOUS_DIMENSION
            + self.ACTION_COUNT
            + len(self.encounter_types)
            + len(self.responsibilities)
            + len(self.phases)
        )

    @staticmethod
    def _one_hot(value: object, categories: Sequence[object]) -> np.ndarray:
        encoded = np.zeros(len(categories), dtype=np.float32)
        try:
            encoded[categories.index(value)] = 1.0
        except ValueError as exc:
            raise ValueError(f"unsupported candidate category: {value!r}") from exc
        return encoded

    def encode(self, features: CandidateEncounterFeatures) -> np.ndarray:
        """Return one finite normalized feature vector."""

        continuous = np.asarray(
            (
                features.predicted_dcpa / self.dcpa_scale,
                features.predicted_tcpa / self.tcpa_scale,
                features.relative_bearing / np.pi,
                features.ownship_speed_command / self.speed_command_scale,
                features.ownship_yaw_rate_command
                / self.yaw_rate_command_scale,
            ),
            dtype=np.float32,
        )
        continuous = np.clip(
            continuous, -self.feature_clip, self.feature_clip
        )
        encoded = np.concatenate(
            (
                continuous,
                self._one_hot(
                    int(features.resolved_action_id), tuple(range(self.ACTION_COUNT))
                ),
                self._one_hot(features.encounter_type, self.encounter_types),
                self._one_hot(features.responsibility, self.responsibilities),
                self._one_hot(features.phase, self.phases),
            )
        )
        if encoded.shape != (self.dimension,) or not np.isfinite(encoded).all():
            raise FloatingPointError("candidate feature encoding is invalid")
        return encoded

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return the exact, persisted feature order."""

        return (
            "predicted_dcpa",
            "predicted_tcpa",
            "relative_bearing",
            "executed_speed_command",
            "executed_yaw_rate_command",
            *(f"resolved_action_id={index}" for index in range(self.ACTION_COUNT)),
            *(f"encounter_type={item.value}" for item in self.encounter_types),
            *(f"responsibility={item.value}" for item in self.responsibilities),
            *(f"phase={item.value}" for item in self.phases),
        )

    def encode_many(
        self, features: Sequence[CandidateEncounterFeatures]
    ) -> np.ndarray:
        """Return a `(batch, feature_dimension)` encoding."""

        if not features:
            raise ValueError("at least one candidate feature record is required")
        return np.stack([self.encode(item) for item in features], axis=0)


@dataclass(frozen=True)
class ActionConditionedTransitionLoss:
    """Supervised transition loss and explicit base-regularization terms."""

    total: torch.Tensor
    negative_log_likelihood: torch.Tensor
    kl_to_base: torch.Tensor
    residual_l2: torch.Tensor


class ActionConditionedTransitionResidual(nn.Module):
    """Add a small bounded residual to duration-aware base transition logits."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.feature_encoder = CandidateFeatureEncoder(config)
        self.mode_count = len(ALL_MODES)
        hidden_dimension = int(config["hidden_dimension"])
        self.residual_logit_bound = float(config["residual_logit_bound"])
        self.kl_to_base_weight = float(config["kl_to_base_weight"])
        self.residual_l2_weight = float(config["residual_l2_weight"])
        self.network = nn.Sequential(
            nn.Linear(self.feature_encoder.dimension, hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension, self.mode_count * self.mode_count),
        )
        final_layer = self.network[-1]
        if not isinstance(final_layer, nn.Linear):
            raise TypeError("action-conditioned residual requires a linear output")
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)
        self.supervised_update_count = 0

    @property
    def feature_dimension(self) -> int:
        """Number of normalized continuous and categorical inputs."""

        return self.feature_encoder.dimension

    @property
    def has_supervised_updates(self) -> bool:
        """Whether explicit simulator-label supervision has updated this model."""

        return self.supervised_update_count > 0

    def mark_supervised_updates(self, count: int) -> None:
        """Attach non-parameter training provenance to the runtime model."""

        if count < 0:
            raise ValueError("supervised update count cannot be negative")
        self.supervised_update_count = int(count)

    def encode_features(
        self,
        features: Sequence[CandidateEncounterFeatures],
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Encode explicit feature records on the model device by default."""

        target_device = (
            next(self.parameters()).device if device is None else torch.device(device)
        )
        return torch.as_tensor(
            self.feature_encoder.encode_many(features),
            dtype=torch.float32,
            device=target_device,
        )

    def residual_logits(self, feature_tensor: torch.Tensor) -> torch.Tensor:
        """Return bounded residual logits shaped `(batch, source, destination)`."""

        if (
            feature_tensor.ndim != 2
            or feature_tensor.shape[1] != self.feature_dimension
        ):
            raise ValueError(
                "feature_tensor must have shape (batch, feature_dimension)"
            )
        raw = self.network(feature_tensor)
        residual = self.residual_logit_bound * torch.tanh(raw)
        residual = residual.reshape(-1, self.mode_count, self.mode_count)
        if not torch.isfinite(residual).all():
            raise FloatingPointError("transition residual contains NaN or infinity")
        return residual

    def forward(
        self,
        feature_tensor: torch.Tensor,
        base_probabilities: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return row-stochastic conditioned probabilities and bounded residuals."""

        residual = self.residual_logits(feature_tensor)
        base = base_probabilities.to(
            device=feature_tensor.device, dtype=feature_tensor.dtype
        )
        if base.ndim == 2:
            base = base.unsqueeze(0).expand(feature_tensor.shape[0], -1, -1)
        expected = (feature_tensor.shape[0], self.mode_count, self.mode_count)
        if base.shape != expected:
            raise ValueError(f"base_probabilities must have shape {expected}")
        if (
            not torch.isfinite(base).all()
            or torch.any(base <= 0.0)
            or not torch.allclose(
                base.sum(dim=2),
                torch.ones_like(base.sum(dim=2)),
                atol=1.0e-6,
            )
        ):
            raise ValueError("base transition probabilities must be positive rows")
        probabilities = torch.softmax(torch.log(base) + residual, dim=2)
        if not torch.isfinite(probabilities).all():
            raise FloatingPointError("conditioned transition is NaN or infinite")
        return probabilities, residual

    def transition_matrix(
        self,
        base_probabilities: np.ndarray,
        features: CandidateEncounterFeatures,
    ) -> np.ndarray:
        """Evaluate one conditioned transition matrix without gradient tracking."""

        device = next(self.parameters()).device
        encoded = self.encode_features([features], device=device)
        base = torch.as_tensor(
            np.asarray(base_probabilities, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            probabilities, _ = self(encoded, base)
        matrix = probabilities[0].cpu().numpy().astype(np.float64)
        if not np.allclose(matrix.sum(axis=1), 1.0, atol=1.0e-7):
            raise FloatingPointError("conditioned transition rows do not sum to one")
        return matrix

    def supervised_loss(
        self,
        feature_tensor: torch.Tensor,
        base_probabilities: torch.Tensor,
        source_modes: torch.Tensor,
        next_modes: torch.Tensor,
    ) -> ActionConditionedTransitionLoss:
        """Train only from explicit `(features, source_mode, next_mode)` labels."""

        probabilities, residual = self(feature_tensor, base_probabilities)
        batch_size = feature_tensor.shape[0]
        source = source_modes.to(
            device=feature_tensor.device, dtype=torch.long
        ).reshape(-1)
        destination = next_modes.to(
            device=feature_tensor.device, dtype=torch.long
        ).reshape(-1)
        if source.shape != (batch_size,) or destination.shape != (batch_size,):
            raise ValueError("one source and next mode label is required per sample")
        if (
            torch.any(source < 0)
            or torch.any(source >= self.mode_count)
            or torch.any(destination < 0)
            or torch.any(destination >= self.mode_count)
        ):
            raise ValueError("transition mode labels are out of range")
        rows = probabilities[torch.arange(batch_size, device=source.device), source]
        negative_log_likelihood = F.nll_loss(
            torch.log(rows.clamp_min(torch.finfo(rows.dtype).tiny)), destination
        )
        base = base_probabilities.to(
            device=probabilities.device, dtype=probabilities.dtype
        )
        if base.ndim == 2:
            base = base.unsqueeze(0).expand(batch_size, -1, -1)
        kl_to_base = (
            probabilities
            * (
                torch.log(probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny))
                - torch.log(base.clamp_min(torch.finfo(base.dtype).tiny))
            )
        ).sum(dim=2).mean()
        residual_l2 = residual.square().mean()
        total = (
            negative_log_likelihood
            + self.kl_to_base_weight * kl_to_base
            + self.residual_l2_weight * residual_l2
        )
        if not all(
            torch.isfinite(value)
            for value in (total, negative_log_likelihood, kl_to_base, residual_l2)
        ):
            raise FloatingPointError("action-conditioned transition loss is invalid")
        return ActionConditionedTransitionLoss(
            total=total,
            negative_log_likelihood=negative_log_likelihood,
            kl_to_base=kl_to_base,
            residual_l2=residual_l2,
        )
