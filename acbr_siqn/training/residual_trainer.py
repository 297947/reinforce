"""Supervised Phase 6 residual training from explicit Phase 7 records."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
)
from acbr_siqn.belief.duration_model import DurationAwareTransitionModel
from acbr_siqn.belief.mode_definitions import ALL_MODES, MODE_INDEX
from acbr_siqn.training.checkpointing import checkpoint_identifier, current_git_commit
from acbr_siqn.training.transition_dataset import (
    MODE_TRANSITION_DATASET_VERSION,
    ModeTransitionDataset,
    ModeTransitionRecord,
)
from acbr_siqn.utils.seeding import seed_everything


RESIDUAL_TRAINING_ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class ResidualTrainingResult:
    """Finite losses from the latest explicit-label optimizer update."""

    optimizer_steps: int
    total_loss: float
    negative_log_likelihood: float
    kl_to_base: float
    residual_l2: float
    gradient_norm: float


def _load_artifact_payload(
    path: str | Path, map_location: str | torch.device
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError("residual artifact root must be a dictionary")
    if payload.get("artifact_version") != RESIDUAL_TRAINING_ARTIFACT_VERSION:
        raise ValueError("incompatible residual training artifact version")
    if payload.get("dataset_version") != MODE_TRANSITION_DATASET_VERSION:
        raise ValueError("incompatible mode-transition dataset version")
    return payload


def _validate_artifact_config(
    payload: dict[str, Any], config: dict[str, Any]
) -> None:
    artifact_config = payload.get("resolved_config")
    if not isinstance(artifact_config, dict):
        raise ValueError("residual artifact has no resolved configuration")
    for group in ("action_space", "belief", "prediction", "colregs"):
        if artifact_config.get(group) != config.get(group):
            raise ValueError(
                f"residual artifact is incompatible with configured {group} contract"
            )


def load_residual_model_artifact(
    path: str | Path,
    model: ActionConditionedTransitionResidual,
    config: dict[str, Any],
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load trained residual weights for Phase 7 collection/training use."""

    source = Path(path)
    if source.is_dir():
        from acbr_siqn.training.residual_certification import (
            load_certified_artifact,
        )

        certified, metadata = load_certified_artifact(source, config)
        model.load_state_dict(certified.state_dict(), strict=True)
        model.mark_supervised_updates(certified.supervised_update_count)
        return metadata
    payload = _load_artifact_payload(path, map_location)
    _validate_artifact_config(payload, config)
    model.load_state_dict(payload["model_state_dict"])
    model.mark_supervised_updates(int(payload["optimizer_steps"]))
    return {
        "optimizer_steps": int(payload["optimizer_steps"]),
        "dataset_record_count": int(payload["dataset_record_count"]),
        "dataset_scenario_ids": tuple(payload["dataset_scenario_ids"]),
        "dataset_seeds": tuple(int(item) for item in payload["dataset_seeds"]),
        "artifact_id": checkpoint_identifier(path),
    }


class ActionConditionedResidualTrainer:
    """Fit bounded transition residuals without generator-family features."""

    def __init__(
        self,
        config: dict[str, Any],
        model: ActionConditionedTransitionResidual | None = None,
        device: str | torch.device = "cpu",
    ):
        self.config = copy.deepcopy(config)
        self.device = torch.device(device)
        seed_everything(int(config["training"]["seed"]) + 761)
        self.model = (
            ActionConditionedTransitionResidual(
                config["belief"]["action_conditioned_residual"]
            )
            if model is None
            else model
        ).to(self.device)
        data_config = config["training"]["action_conditioned_data"]
        self.batch_size = int(data_config["batch_size"])
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(data_config["learning_rate"])
        )
        self.gradient_clip_norm = float(config["training"]["gradient_clip_norm"])
        self.transition_model = DurationAwareTransitionModel(
            config["belief"]["transition"]
        )
        self.rng = np.random.default_rng(int(config["training"]["seed"]) + 761)
        self.optimizer_steps = 0

    def _base_probabilities(
        self, records: Sequence[ModeTransitionRecord]
    ) -> torch.Tensor:
        matrices: list[np.ndarray] = []
        for record in records:
            durations = np.ones(len(ALL_MODES), dtype=np.float64)
            durations[MODE_INDEX[record.source_mode]] = float(record.source_duration)
            matrices.append(self.transition_model.matrix(durations))
        return torch.as_tensor(
            np.stack(matrices), dtype=torch.float32, device=self.device
        )

    def train_batch(
        self, records: Sequence[ModeTransitionRecord]
    ) -> ResidualTrainingResult:
        """Execute one CPU/GPU update from train-partition explicit labels."""

        if not records:
            raise ValueError("residual training batch cannot be empty")
        if any(record.partition != "train" for record in records):
            raise ValueError(
                "action-conditioned residual updates require train-partition records"
            )
        self.model.train()
        features = self.model.encode_features(
            [record.candidate_features for record in records], device=self.device
        )
        base_probabilities = self._base_probabilities(records)
        source_modes = torch.as_tensor(
            [MODE_INDEX[record.source_mode] for record in records],
            dtype=torch.long,
            device=self.device,
        )
        next_modes = torch.as_tensor(
            [MODE_INDEX[record.next_mode] for record in records],
            dtype=torch.long,
            device=self.device,
        )
        self.optimizer.zero_grad(set_to_none=True)
        losses = self.model.supervised_loss(
            features,
            base_probabilities,
            source_modes,
            next_modes,
        )
        losses.total.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.gradient_clip_norm
        )
        if not torch.isfinite(torch.as_tensor(gradient_norm)):
            raise FloatingPointError("action-conditioned residual gradient is invalid")
        self.optimizer.step()
        if not all(
            torch.isfinite(parameter).all() for parameter in self.model.parameters()
        ):
            raise FloatingPointError("action-conditioned residual parameters are invalid")
        self.optimizer_steps += 1
        self.model.mark_supervised_updates(self.optimizer_steps)
        return ResidualTrainingResult(
            optimizer_steps=self.optimizer_steps,
            total_loss=float(losses.total.detach().cpu()),
            negative_log_likelihood=float(
                losses.negative_log_likelihood.detach().cpu()
            ),
            kl_to_base=float(losses.kl_to_base.detach().cpu()),
            residual_l2=float(losses.residual_l2.detach().cpu()),
            gradient_norm=float(torch.as_tensor(gradient_norm).detach().cpu()),
        )

    def train_dataset(
        self, dataset: ModeTransitionDataset, updates: int
    ) -> ResidualTrainingResult:
        """Run a configured number of deterministic sampled updates."""

        if updates <= 0:
            raise ValueError("residual update count must be positive")
        for group in ("action_space", "belief", "prediction", "colregs"):
            if dataset.resolved_config.get(group) != self.config.get(group):
                raise ValueError(
                    "mode-transition dataset is incompatible with configured "
                    f"{group} contract"
                )
        if len(dataset.records) < self.batch_size:
            raise ValueError(
                f"dataset contains {len(dataset.records)} records, but batch size is "
                f"{self.batch_size}"
            )
        result: ResidualTrainingResult | None = None
        for _ in range(int(updates)):
            indices = self.rng.choice(
                len(dataset.records), size=self.batch_size, replace=False
            )
            result = self.train_batch(
                [dataset.records[int(index)] for index in indices]
            )
        if result is None:
            raise RuntimeError("residual training produced no update")
        return result

    def save(self, path: str | Path, dataset: ModeTransitionDataset) -> str:
        """Save explicit-label model/optimizer state and dataset provenance."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "artifact_version": RESIDUAL_TRAINING_ARTIFACT_VERSION,
                "dataset_version": MODE_TRANSITION_DATASET_VERSION,
                "dataset_label_source": dataset.label_source,
                "dataset_record_count": len(dataset.records),
                "dataset_scenario_ids": dataset.scenario_ids,
                "dataset_seeds": dataset.seeds,
                "resolved_config": copy.deepcopy(self.config),
                "git_commit_hash": current_git_commit(),
                "optimizer_steps": self.optimizer_steps,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            },
            destination,
        )
        return checkpoint_identifier(destination)

    def load(self, path: str | Path) -> dict[str, Any]:
        """Restore an explicit-label residual artifact with version checks."""

        payload = _load_artifact_payload(path, self.device)
        _validate_artifact_config(payload, self.config)
        self.model.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.optimizer_steps = int(payload["optimizer_steps"])
        self.model.mark_supervised_updates(self.optimizer_steps)
        self.rng.bit_generator.state = copy.deepcopy(payload["rng_state"])
        return {
            "optimizer_steps": self.optimizer_steps,
            "dataset_record_count": int(payload["dataset_record_count"]),
            "dataset_scenario_ids": tuple(payload["dataset_scenario_ids"]),
            "dataset_seeds": tuple(int(item) for item in payload["dataset_seeds"]),
            "artifact_id": checkpoint_identifier(path),
        }
