"""Versioned Phase 2 checkpoint save/load utilities."""

from __future__ import annotations

import copy
import hashlib
import subprocess
from pathlib import Path
from typing import Any

import torch

from acbr_siqn.policy.model import Phase2Policy
from acbr_siqn.training.replay_buffer import REPLAY_BUFFER_VERSION


CHECKPOINT_FORMAT_VERSION = 1


class CheckpointVersionError(ValueError):
    """Raised when a checkpoint cannot be interpreted safely."""


def current_git_commit(workdir: str | Path | None = None) -> str | None:
    """Return the current Git commit when the repository metadata is available."""

    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=workdir,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    commit = completed.stdout.strip()
    return commit or None


def save_checkpoint(
    path: str | Path,
    policy: Phase2Policy,
    target_policy: Phase2Policy,
    optimizer: torch.optim.Optimizer,
    resolved_config: dict[str, Any],
    random_seed: int,
    training_step: int,
    normalization_statistics: dict[str, Any] | None = None,
    git_commit_hash: str | None = None,
    auxiliary_models: dict[str, torch.nn.Module] | None = None,
    auxiliary_optimizers: dict[str, torch.optim.Optimizer] | None = None,
    training_state: dict[str, Any] | None = None,
) -> None:
    """Save all metadata required by the project checkpoint contract."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "model_architecture_version": policy.architecture_version,
        "observation_feature_schema_version": (
            policy.observation_feature_schema_version
        ),
        "target_feature_dimension": policy.target_feature_dimension,
        "replay_buffer_version": REPLAY_BUFFER_VERSION,
        "resolved_config": copy.deepcopy(resolved_config),
        "random_seed": int(random_seed),
        "git_commit_hash": (
            current_git_commit()
            if git_commit_hash is None
            else git_commit_hash
        ),
        "normalization_statistics": copy.deepcopy(
            normalization_statistics or {"type": "identity"}
        ),
        "training_step": int(training_step),
        "policy_state_dict": policy.state_dict(),
        "target_policy_state_dict": target_policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "auxiliary_model_state_dicts": {
            name: module.state_dict()
            for name, module in (auxiliary_models or {}).items()
        },
        "auxiliary_optimizer_state_dicts": {
            name: auxiliary_optimizer.state_dict()
            for name, auxiliary_optimizer in (auxiliary_optimizers or {}).items()
        },
        "training_state": copy.deepcopy(training_state or {}),
    }
    torch.save(payload, destination)


def load_checkpoint(
    path: str | Path,
    policy: Phase2Policy,
    target_policy: Phase2Policy,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    auxiliary_models: dict[str, torch.nn.Module] | None = None,
    auxiliary_optimizers: dict[str, torch.optim.Optimizer] | None = None,
) -> dict[str, Any]:
    """Restore model/optimizer state after checking all format versions."""

    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint root must be a dictionary")
    if payload.get("checkpoint_format_version") != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointVersionError("incompatible checkpoint format version")
    if payload.get("model_architecture_version") != policy.architecture_version:
        raise CheckpointVersionError("incompatible model architecture version")
    saved_feature_schema = payload.get("observation_feature_schema_version", 1)
    if saved_feature_schema != policy.observation_feature_schema_version:
        raise CheckpointVersionError(
            "incompatible observation feature schema version"
        )
    saved_target_dimension = payload.get("target_feature_dimension", 8)
    if saved_target_dimension != policy.target_feature_dimension:
        raise CheckpointVersionError("incompatible target feature dimension")
    if payload.get("replay_buffer_version") != REPLAY_BUFFER_VERSION:
        raise CheckpointVersionError("incompatible replay-buffer version")
    policy.load_state_dict(payload["policy_state_dict"])
    target_policy.load_state_dict(payload["target_policy_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    saved_auxiliary_models = payload.get("auxiliary_model_state_dicts", {})
    saved_auxiliary_optimizers = payload.get("auxiliary_optimizer_state_dicts", {})
    for name, module in (auxiliary_models or {}).items():
        if name not in saved_auxiliary_models:
            raise CheckpointVersionError(
                f"checkpoint is missing auxiliary model {name!r}"
            )
        module.load_state_dict(saved_auxiliary_models[name])
    for name, auxiliary_optimizer in (auxiliary_optimizers or {}).items():
        if name not in saved_auxiliary_optimizers:
            raise CheckpointVersionError(
                f"checkpoint is missing auxiliary optimizer {name!r}"
            )
        auxiliary_optimizer.load_state_dict(saved_auxiliary_optimizers[name])
    return {
        "resolved_config": payload["resolved_config"],
        "random_seed": payload["random_seed"],
        "git_commit_hash": payload["git_commit_hash"],
        "normalization_statistics": payload["normalization_statistics"],
        "training_step": payload["training_step"],
        "model_architecture_version": payload["model_architecture_version"],
        "observation_feature_schema_version": saved_feature_schema,
        "target_feature_dimension": saved_target_dimension,
        "replay_buffer_version": payload["replay_buffer_version"],
        "training_state": copy.deepcopy(payload.get("training_state", {})),
        "checkpoint_id": checkpoint_identifier(path),
    }


def checkpoint_identifier(path: str | Path) -> str:
    """Return a content-derived identifier for an existing checkpoint file."""

    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"
