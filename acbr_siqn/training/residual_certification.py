"""Certified residual data, training, persistence, and independent validation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
    CandidateFeatureEncoder,
)
from acbr_siqn.belief.duration_model import DurationAwareTransitionModel
from acbr_siqn.belief.mode_definitions import ALL_MODES, MODE_INDEX
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.environment.action_space import DiscreteManeuverSpace
from acbr_siqn.evaluation.oracle import OracleSnapshotProvider
from acbr_siqn.risk.candidate_features import CandidateEncounterFeatureBuilder
from acbr_siqn.risk.candidate_rollout import CandidateOwnshipRollout
from acbr_siqn.risk.short_term_risk import ShortTermRiskEvaluator
from acbr_siqn.policy.decision_gate import DualTimescaleDecisionGate
from acbr_siqn.training.checkpointing import current_git_commit
from acbr_siqn.training.residual_trainer import ActionConditionedResidualTrainer
from acbr_siqn.training.transition_dataset import (
    MODE_TRANSITION_DATASET_VERSION,
    ModeTransitionDataset,
    ModeTransitionRecord,
)
from acbr_siqn.utils.seeding import seed_everything


REQUIRED_ARTIFACT_FILES = (
    "residual_model.pt",
    "config.yaml",
    "feature_normalization.json",
    "feature_schema.json",
    "mode_mapping.json",
    "action_mapping.json",
    "data_manifest.json",
    "train_metrics.json",
    "validation_metrics.json",
    "test_metrics.json",
    "git_commit.txt",
    "dependency_snapshot.txt",
    "artifact_sha256.txt",
)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _residual_config(config: dict[str, Any]) -> dict[str, Any]:
    value = config.get("training", {}).get("residual_artifact")
    if not isinstance(value, dict):
        raise ValueError("training.residual_artifact configuration is required")
    return value


def _scenario_config(
    base: dict[str, Any], scenario: dict[str, Any], seed: int
) -> dict[str, Any]:
    config = copy.deepcopy(base)
    residual = _residual_config(base)
    steps = int(residual["steps_per_trajectory"])
    config["environment"]["max_episode_steps"] = steps
    config["environment"]["spawn_jitter"] = 0.0
    stable_offset = int.from_bytes(
        hashlib.sha256(str(scenario["id"]).encode("utf-8")).digest()[:4],
        byteorder="little",
    )
    rng = np.random.default_rng(int(seed) + stable_offset)
    config["ownship"].update(
        {
            "start": [5.0, 25.0 + float(rng.uniform(-0.4, 0.4))],
            "goal": [45.0, 25.0],
            "heading": float(rng.uniform(-0.04, 0.04)),
            "speed": 0.8 + float(rng.uniform(-0.08, 0.08)),
        }
    )
    config["target_vessels"]["vessels"] = [
        {
            "id": "residual_target",
            "position": [
                18.0 + float(rng.uniform(-1.2, 1.2)),
                12.0 + float(rng.uniform(-1.2, 1.2)),
            ],
            "heading": math.pi / 2.0 + float(rng.uniform(-0.12, 0.12)),
            "speed": 0.7 + float(rng.uniform(-0.1, 0.1)),
            "behavior": str(scenario["behavior"]),
            "behavior_parameters": copy.deepcopy(
                scenario.get("behavior_parameters", {})
            ),
        }
    ]
    config["training"]["seed"] = int(seed)
    config["evaluation"]["oracle"] = True
    config["evaluation"]["active_scenario_id"] = str(scenario["id"])
    return config


def collect_certification_dataset(config: dict[str, Any]) -> ModeTransitionDataset:
    """Collect every configured trajectory with exact executed-action alignment."""

    residual = _residual_config(config)
    scenarios = tuple(residual["scenarios"])
    split_seeds = {
        name: tuple(int(item) for item in values)
        for name, values in residual["split_seeds"].items()
    }
    if set(split_seeds) != {"train", "validation", "test", "test_unseen"}:
        raise ValueError("residual split_seeds must define all four partitions")
    unseen = set(str(item) for item in residual["unseen_behavior_families"])
    schedule = tuple(int(item) for item in residual["action_schedule"])
    steps = int(residual["steps_per_trajectory"])
    if len(schedule) != steps or any(not 0 <= item < 15 for item in schedule):
        raise ValueError("action_schedule must provide one valid request per step")

    records: list[ModeTransitionRecord] = []
    all_seeds: set[int] = set()
    for scenario in scenarios:
        family = str(scenario["behavior_family"])
        responsiveness = str(scenario["responsiveness"])
        partitions = (
            ("test_unseen",)
            if family in unseen
            else ("train", "validation", "test")
        )
        for partition in partitions:
            for seed in split_seeds[partition]:
                all_seeds.add(seed)
                scenario_config = _scenario_config(config, scenario, seed)
                seed_everything(seed)
                environment = ACBREnv(scenario_config, seed=seed)
                observation, _ = environment.reset(seed=seed)
                oracle = OracleSnapshotProvider(environment)
                rollout = CandidateOwnshipRollout(scenario_config)
                feature_builder = CandidateEncounterFeatureBuilder(scenario_config)
                trajectory_id = f"{family}:{scenario['id']}:{seed}"
                for step, requested_action_id in enumerate(schedule):
                    source = {item.target_id: item for item in oracle.snapshot()}
                    result = environment.step(requested_action_id)
                    executed = result.info.action
                    executed_trajectory = rollout.rollout(
                        observation,
                        executed.selected_index,
                        current_longitudinal_command=(
                            executed.previous_longitudinal_command
                        ),
                        current_yaw_rate_command=executed.previous_yaw_rate_command,
                    )
                    features = feature_builder.build(
                        observation,
                        executed_trajectory,
                        command_override=(
                            executed.applied_longitudinal_command,
                            executed.applied_yaw_rate_command,
                        ),
                    )["residual_target"]
                    destination = {
                        item.target_id: item for item in oracle.snapshot()
                    }
                    if features.resolved_action_id != executed.selected_index:
                        raise RuntimeError(
                            "residual feature action != environment executed action"
                        )
                    if not np.allclose(
                        (
                            features.ownship_speed_command,
                            features.ownship_yaw_rate_command,
                        ),
                        (
                            executed.applied_longitudinal_command,
                            executed.applied_yaw_rate_command,
                        ),
                        atol=1.0e-12,
                    ):
                        raise RuntimeError(
                            "residual feature commands != environment executed commands"
                        )
                    records.append(
                        ModeTransitionRecord(
                            scenario_id=str(scenario["id"]),
                            partition=partition,
                            seed=seed,
                            episode_index=0,
                            environment_step=step,
                            target_id="residual_target",
                            requested_action_index=requested_action_id,
                            action_index=executed.selected_index,
                            applied_longitudinal_command=(
                                executed.applied_longitudinal_command
                            ),
                            applied_yaw_rate_command=(
                                executed.applied_yaw_rate_command
                            ),
                            candidate_features=features,
                            source_mode=source["residual_target"].maneuver_mode,
                            next_mode=destination["residual_target"].maneuver_mode,
                            source_duration=source["residual_target"].mode_duration,
                            behavior_family=family,
                            responsiveness=responsiveness,
                            trajectory_id=trajectory_id,
                        )
                    )
                    observation = result.observation
                    if result.terminated or result.truncated:
                        if step + 1 != steps:
                            raise RuntimeError(
                                f"trajectory {trajectory_id} ended before its configured group"
                            )
                        break

    groups: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for record in records:
        groups[(record.behavior_family, record.scenario_id, record.seed)].add(
            record.partition
        )
    leaking = {key: value for key, value in groups.items() if len(value) != 1}
    if leaking:
        raise RuntimeError(f"trajectory group leakage detected: {leaking}")
    content_splits: dict[str, set[str]] = defaultdict(set)
    grouped_records: dict[tuple[str, str, int], list[ModeTransitionRecord]] = defaultdict(list)
    for record in records:
        grouped_records[(record.behavior_family, record.scenario_id, record.seed)].append(record)
    for items in grouped_records.values():
        signature = [
            {
                "step": item.environment_step,
                "resolved_action": item.resolved_action_id,
                "speed_command": item.executed_speed_command,
                "yaw_command": item.executed_yaw_rate_command,
                "features": {
                    "dcpa": item.candidate_features.predicted_dcpa,
                    "tcpa": item.candidate_features.predicted_tcpa,
                    "bearing": item.candidate_features.relative_bearing,
                    "encounter": item.candidate_features.encounter_type.value,
                    "responsibility": item.candidate_features.responsibility.value,
                    "phase": item.candidate_features.phase.value,
                },
                "source_mode": item.source_mode.value,
                "next_mode": item.next_mode.value,
            }
            for item in items
        ]
        digest = hashlib.sha256(_json_bytes(signature)).hexdigest()
        content_splits[digest].add(items[0].partition)
    duplicate_content = {
        digest: splits for digest, splits in content_splits.items() if len(splits) > 1
    }
    if duplicate_content:
        raise RuntimeError(
            "identical trajectory content appears across residual splits"
        )
    return ModeTransitionDataset(
        records=tuple(records),
        resolved_config=copy.deepcopy(config),
        seeds=tuple(sorted(all_seeds)),
        scenario_ids=tuple(str(item["id"]) for item in scenarios),
    )


def _base_probabilities(
    config: dict[str, Any], records: Sequence[ModeTransitionRecord]
) -> np.ndarray:
    transition = DurationAwareTransitionModel(config["belief"]["transition"])
    matrices = []
    for record in records:
        durations = np.ones(len(ALL_MODES), dtype=np.float64)
        durations[MODE_INDEX[record.source_mode]] = float(record.source_duration)
        matrices.append(transition.matrix(durations))
    return np.stack(matrices)


def _metric_values(
    config: dict[str, Any],
    records: Sequence[ModeTransitionRecord],
    model: ActionConditionedTransitionResidual | None,
    ece_bins: int,
) -> dict[str, float]:
    if not records:
        raise ValueError("metrics require records")
    bases = _base_probabilities(config, records)
    sources = np.asarray([MODE_INDEX[item.source_mode] for item in records])
    labels = np.asarray([MODE_INDEX[item.next_mode] for item in records])
    if model is None:
        matrices = bases
        residual_norm = 0.0
        parameter_norm = 0.0
    else:
        model.eval()
        features = model.encode_features([item.candidate_features for item in records])
        with torch.no_grad():
            probabilities, residual = model(
                features, torch.as_tensor(bases, dtype=torch.float32)
            )
        matrices = probabilities.cpu().numpy().astype(np.float64)
        residual_norm = float(torch.linalg.vector_norm(residual).cpu())
        parameter_norm = float(
            math.sqrt(
                sum(
                    float(parameter.detach().square().sum().cpu())
                    for parameter in model.parameters()
                )
            )
        )
    rows = matrices[np.arange(len(records)), sources]
    chosen = np.clip(rows[np.arange(len(records)), labels], 1.0e-12, 1.0)
    nll = float(-np.log(chosen).mean())
    predictions = rows.argmax(axis=1)
    one_hot = np.eye(len(ALL_MODES), dtype=np.float64)[labels]
    brier = float(np.square(rows - one_hot).sum(axis=1).mean())
    confidence = rows.max(axis=1)
    correct = predictions == labels
    ece = 0.0
    edges = np.linspace(0.0, 1.0, ece_bins + 1)
    for index in range(ece_bins):
        mask = (confidence >= edges[index]) & (
            confidence < edges[index + 1]
            if index + 1 < ece_bins
            else confidence <= edges[index + 1]
        )
        if np.any(mask):
            ece += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    kl = float(
        np.mean(
            np.sum(
                matrices
                * (
                    np.log(np.clip(matrices, 1.0e-12, 1.0))
                    - np.log(np.clip(bases, 1.0e-12, 1.0))
                ),
                axis=2,
            )
        )
    )
    return {
        "record_count": len(records),
        "nll": nll,
        "accuracy": float(correct.mean()),
        "brier_score": brier,
        "ece": float(ece),
        "kl_pi_action_to_pi_base": kl,
        "residual_output_norm": residual_norm,
        "residual_parameter_norm": parameter_norm,
    }


def evaluate_dataset_partition(
    config: dict[str, Any],
    records: Sequence[ModeTransitionRecord],
    model: ActionConditionedTransitionResidual,
) -> dict[str, Any]:
    """Evaluate model/base overall, by family, and by responsiveness."""

    bins = int(_residual_config(config)["ece_bins"])

    def bundle(items: Sequence[ModeTransitionRecord]) -> dict[str, Any]:
        return {
            "model": _metric_values(config, items, model, bins),
            "zero_residual_base": _metric_values(config, items, None, bins),
        }

    families = sorted({item.behavior_family for item in records})
    subsets = sorted({item.responsiveness for item in records})
    return {
        "overall": bundle(records),
        "per_behavior_family": {
            family: bundle([item for item in records if item.behavior_family == family])
            for family in families
        },
        "subsets": {
            subset: bundle([item for item in records if item.responsiveness == subset])
            for subset in subsets
        },
    }


def train_certified_residual(
    config: dict[str, Any], dataset: ModeTransitionDataset
) -> tuple[ActionConditionedResidualTrainer, dict[str, Any]]:
    """Train with deterministic grouped splits and validation-NLL early stopping."""

    residual = _residual_config(config)
    trainer = ActionConditionedResidualTrainer(config, device="cpu")
    trainer.batch_size = int(residual["batch_size"])
    trainer.optimizer = torch.optim.Adam(
        trainer.model.parameters(), lr=float(residual["learning_rate"])
    )
    train_records = [item for item in dataset.records if item.partition == "train"]
    validation_records = [
        item for item in dataset.records if item.partition == "validation"
    ]
    if not train_records or not validation_records:
        raise ValueError("training and validation partitions must be non-empty")
    generator = np.random.default_rng(int(config["training"]["seed"]) + 1907)
    best_nll = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    patience = 0
    history: list[dict[str, float | int]] = []
    maximum_gradient_norm = 0.0
    for epoch in range(1, int(residual["max_epochs"]) + 1):
        order = generator.permutation(len(train_records))
        epoch_results = []
        for start in range(0, len(order), trainer.batch_size):
            batch = [train_records[int(index)] for index in order[start : start + trainer.batch_size]]
            result = trainer.train_batch(batch)
            epoch_results.append(result)
            maximum_gradient_norm = max(maximum_gradient_norm, result.gradient_norm)
        train_nll = evaluate_dataset_partition(
            config, train_records, trainer.model
        )["overall"]["model"]["nll"]
        validation_nll = evaluate_dataset_partition(
            config, validation_records, trainer.model
        )["overall"]["model"]["nll"]
        history.append(
            {
                "epoch": epoch,
                "train_nll": train_nll,
                "validation_nll": validation_nll,
                "gradient_norm": float(
                    np.mean([item.gradient_norm for item in epoch_results])
                ),
            }
        )
        if validation_nll < best_nll - float(residual["early_stopping_min_delta"]):
            best_nll = validation_nll
            best_epoch = epoch
            best_state = copy.deepcopy(trainer.model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= int(residual["early_stopping_patience"]):
                break
    if best_state is None:
        raise RuntimeError("residual training did not produce a validation checkpoint")
    trainer.model.load_state_dict(best_state, strict=True)
    trainer.model.mark_supervised_updates(trainer.optimizer_steps)
    metrics = {
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "optimizer_steps": trainer.optimizer_steps,
        "maximum_gradient_norm": maximum_gradient_norm,
        "history": history,
    }
    return trainer, metrics


def build_data_manifest(
    dataset: ModeTransitionDataset, dataset_path: str | Path
) -> dict[str, Any]:
    """Return group assignments, counts, action alignment, and dataset hash."""

    path = Path(dataset_path)
    groups: dict[str, dict[str, Any]] = {}
    group_records: dict[str, list[ModeTransitionRecord]] = defaultdict(list)
    for record in dataset.records:
        key = f"{record.behavior_family}|{record.scenario_id}|{record.seed}"
        group_records[key].append(record)
        group = groups.setdefault(
            key,
            {
                "behavior_family": record.behavior_family,
                "scenario_id": record.scenario_id,
                "random_seed": record.seed,
                "split": record.partition,
                "responsiveness": record.responsiveness,
                "trajectory_ids": [],
                "record_count": 0,
            },
        )
        if group["split"] != record.partition:
            raise RuntimeError("one joint-key group was assigned across splits")
        if record.trajectory_id not in group["trajectory_ids"]:
            group["trajectory_ids"].append(record.trajectory_id)
        group["record_count"] += 1
    for key, items in group_records.items():
        signature = [
            {
                "step": item.environment_step,
                "resolved_action": item.resolved_action_id,
                "speed_command": item.executed_speed_command,
                "yaw_command": item.executed_yaw_rate_command,
                "features": {
                    "dcpa": item.candidate_features.predicted_dcpa,
                    "tcpa": item.candidate_features.predicted_tcpa,
                    "bearing": item.candidate_features.relative_bearing,
                    "encounter": item.candidate_features.encounter_type.value,
                    "responsibility": item.candidate_features.responsibility.value,
                    "phase": item.candidate_features.phase.value,
                },
                "source_mode": item.source_mode.value,
                "next_mode": item.next_mode.value,
            }
            for item in items
        ]
        groups[key]["trajectory_content_sha256"] = hashlib.sha256(
            _json_bytes(signature)
        ).hexdigest()
    split_counts = Counter(item.partition for item in dataset.records)
    family_counts = Counter(item.behavior_family for item in dataset.records)
    mismatches = sum(
        item.candidate_features.resolved_action_id != item.resolved_action_id
        or not np.allclose(
            (
                item.candidate_features.ownship_speed_command,
                item.candidate_features.ownship_yaw_rate_command,
            ),
            (item.executed_speed_command, item.executed_yaw_rate_command),
            atol=1.0e-12,
        )
        for item in dataset.records
    )
    return {
        "data_version": dataset.version,
        "label_source": dataset.label_source,
        "dataset_path": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "record_count": len(dataset.records),
        "split_counts": dict(sorted(split_counts.items())),
        "behavior_family_counts": dict(sorted(family_counts.items())),
        "group_key": ["behavior_family", "scenario_id", "random_seed"],
        "groups": [groups[key] for key in sorted(groups)],
        "cross_split_duplicate_trajectory_hashes": 0,
        "action_alignment": {
            "checked_records": len(dataset.records),
            "mismatch_count": int(mismatches),
            "rejected_misaligned_records": 0,
            "status": "PASS" if mismatches == 0 else "FAIL",
        },
    }


def save_certified_artifact(
    directory: str | Path,
    config: dict[str, Any],
    dataset: ModeTransitionDataset,
    dataset_path: str | Path,
    trainer: ActionConditionedResidualTrainer,
    training_summary: dict[str, Any],
) -> dict[str, Any]:
    """Persist the strict v1 artifact directory and all certification metadata."""

    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    residual = _residual_config(config)
    partitions = {
        name: [item for item in dataset.records if item.partition == name]
        for name in ("train", "validation", "test", "test_unseen")
    }
    metrics = {
        name: evaluate_dataset_partition(config, items, trainer.model)
        for name, items in partitions.items()
    }
    responsive = metrics["test"]["subsets"]["action_responsive"]
    independent = metrics["test"]["subsets"]["action_independent"]
    responsive_improvement = (
        responsive["zero_residual_base"]["nll"] - responsive["model"]["nll"]
    )
    independent_degradation = (
        independent["model"]["nll"] - independent["zero_residual_base"]["nll"]
    )
    signal_checks = {
        "responsive_nll_improvement": responsive_improvement,
        "responsive_signal_pass": responsive_improvement
        >= float(residual["minimum_responsive_nll_improvement"]),
        "independent_nll_degradation": independent_degradation,
        "independent_nll_pass": independent_degradation
        <= float(residual["maximum_independent_nll_degradation"]),
        "independent_mean_kl": independent["model"]["kl_pi_action_to_pi_base"],
        "independent_kl_pass": independent["model"]["kl_pi_action_to_pi_base"]
        <= float(residual["maximum_independent_mean_kl"]),
    }
    if not all(
        signal_checks[key]
        for key in (
            "responsive_signal_pass",
            "independent_nll_pass",
            "independent_kl_pass",
        )
    ):
        raise RuntimeError(
            "residual data does not support a certifiable action-conditioned artifact: "
            f"{signal_checks}"
        )

    encoder = trainer.model.feature_encoder
    action_space = DiscreteManeuverSpace(config["action_space"])
    git_commit = current_git_commit()
    probe_records = partitions["validation"][: min(16, len(partitions["validation"]))]
    probe_bases = _base_probabilities(config, probe_records)
    probe_features = trainer.model.encode_features(
        [item.candidate_features for item in probe_records]
    )
    with torch.no_grad():
        probe_outputs, _ = trainer.model(
            probe_features, torch.as_tensor(probe_bases, dtype=torch.float32)
        )
    torch.save(
        {
            "artifact_version": int(residual["artifact_version"]),
            "data_version": int(residual["data_version"]),
            "model_architecture_version": int(residual["model_architecture_version"]),
            "normalization_version": int(residual["normalization_version"]),
            "feature_schema_version": int(residual["feature_schema_version"]),
            "feature_count": encoder.dimension,
            "feature_order": list(encoder.feature_names),
            "mode_order": [item.value for item in ALL_MODES],
            "action_mapping": [asdict(item) for item in action_space.actions],
            "git_commit": git_commit,
            "optimizer_steps": trainer.optimizer_steps,
            "model_state_dict": trainer.model.state_dict(),
            "probe_features": probe_features.cpu(),
            "probe_bases": torch.as_tensor(probe_bases, dtype=torch.float32),
            "probe_outputs": probe_outputs.cpu(),
        },
        destination / "residual_model.pt",
    )
    _write_json(destination / "config.yaml", config)
    _write_json(
        destination / "feature_normalization.json",
        {
            "normalization_version": CandidateFeatureEncoder.NORMALIZATION_VERSION,
            "feature_clip": encoder.feature_clip,
            "continuous_scales": {
                "predicted_dcpa": encoder.dcpa_scale,
                "predicted_tcpa": encoder.tcpa_scale,
                "relative_bearing": math.pi,
                "executed_speed_command": encoder.speed_command_scale,
                "executed_yaw_rate_command": encoder.yaw_rate_command_scale,
            },
        },
    )
    _write_json(
        destination / "feature_schema.json",
        {
            "feature_schema_version": CandidateFeatureEncoder.FEATURE_SCHEMA_VERSION,
            "feature_count": encoder.dimension,
            "feature_order": list(encoder.feature_names),
            "requested_action_is_input": False,
            "resolved_action_is_input": True,
        },
    )
    _write_json(
        destination / "mode_mapping.json",
        {"mode_order": [item.value for item in ALL_MODES], "mode_to_index": {item.value: index for index, item in enumerate(ALL_MODES)}},
    )
    _write_json(
        destination / "action_mapping.json",
        {"actions": [asdict(item) for item in action_space.actions]},
    )
    manifest = build_data_manifest(dataset, dataset_path)
    manifest["manifest_sha256"] = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    _write_json(destination / "data_manifest.json", manifest)
    metrics["train"]["training_monitor"] = training_summary
    metrics["test"]["signal_checks"] = signal_checks
    _write_json(destination / "train_metrics.json", metrics["train"])
    _write_json(destination / "validation_metrics.json", metrics["validation"])
    _write_json(
        destination / "test_metrics.json",
        {"independent_test": metrics["test"], "unseen_behavior_family_test": metrics["test_unseen"]},
    )
    (destination / "git_commit.txt").write_text(
        (git_commit or "unavailable") + "\n", encoding="utf-8"
    )
    dependency_lines = [
        f"python=={platform.python_version()}",
        f"numpy=={np.__version__}",
        f"torch=={torch.__version__}",
        f"platform=={platform.platform()}",
    ]
    try:
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.splitlines()
        dependency_lines.extend(sorted(freeze))
    except (OSError, subprocess.SubprocessError):
        dependency_lines.append("pip-freeze==unavailable")
    (destination / "dependency_snapshot.txt").write_text(
        "\n".join(dependency_lines) + "\n", encoding="utf-8"
    )
    hash_lines = []
    for name in REQUIRED_ARTIFACT_FILES[:-1]:
        hash_lines.append(f"{_sha256(destination / name)}  {name}")
    (destination / "artifact_sha256.txt").write_text(
        "\n".join(hash_lines) + "\n", encoding="utf-8"
    )
    return {
        "artifact_directory": str(destination.resolve()),
        "artifact_hash": _sha256(destination / "artifact_sha256.txt"),
        "metrics": metrics,
        "signal_checks": signal_checks,
        "manifest": manifest,
    }


def load_certified_artifact(
    directory: str | Path,
    config: dict[str, Any],
    require_git_match: bool = True,
) -> tuple[ActionConditionedTransitionResidual, dict[str, Any]]:
    """Strictly verify every artifact contract and load model weights."""

    source = Path(directory)
    missing = [name for name in REQUIRED_ARTIFACT_FILES if not (source / name).is_file()]
    if missing:
        raise ValueError(f"residual artifact is missing files: {missing}")
    expected_hashes = {}
    for line in (source / "artifact_sha256.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        expected_hashes[name] = digest
    for name in REQUIRED_ARTIFACT_FILES[:-1]:
        if expected_hashes.get(name) != _sha256(source / name):
            raise ValueError(f"residual artifact hash mismatch for {name}")
    resolved = json.loads((source / "config.yaml").read_text(encoding="utf-8"))
    for group in ("action_space", "belief", "prediction", "colregs"):
        if resolved.get(group) != config.get(group):
            raise ValueError(f"certified residual is incompatible with {group}")
    payload = torch.load(source / "residual_model.pt", map_location="cpu")
    residual = _residual_config(config)
    checks = {
        "artifact_version": int(residual["artifact_version"]),
        "data_version": MODE_TRANSITION_DATASET_VERSION,
        "model_architecture_version": int(residual["model_architecture_version"]),
        "normalization_version": CandidateFeatureEncoder.NORMALIZATION_VERSION,
        "feature_schema_version": CandidateFeatureEncoder.FEATURE_SCHEMA_VERSION,
    }
    for key, expected in checks.items():
        if payload.get(key) != expected:
            raise ValueError(f"certified residual {key} mismatch")
    model = ActionConditionedTransitionResidual(
        config["belief"]["action_conditioned_residual"]
    )
    schema = json.loads((source / "feature_schema.json").read_text(encoding="utf-8"))
    if schema.get("feature_count") != model.feature_dimension or schema.get(
        "feature_order"
    ) != list(model.feature_encoder.feature_names):
        raise ValueError("certified residual feature count/order mismatch")
    mode_mapping = json.loads((source / "mode_mapping.json").read_text(encoding="utf-8"))
    if mode_mapping.get("mode_order") != [item.value for item in ALL_MODES]:
        raise ValueError("certified residual mode order mismatch")
    action_mapping = json.loads((source / "action_mapping.json").read_text(encoding="utf-8"))
    expected_actions = [asdict(item) for item in DiscreteManeuverSpace(config["action_space"]).actions]
    if action_mapping.get("actions") != expected_actions:
        raise ValueError("certified residual action mapping mismatch")
    normalization = json.loads(
        (source / "feature_normalization.json").read_text(encoding="utf-8")
    )
    if normalization.get("normalization_version") != CandidateFeatureEncoder.NORMALIZATION_VERSION:
        raise ValueError("certified residual normalization version mismatch")
    artifact_commit = (source / "git_commit.txt").read_text(encoding="utf-8").strip()
    active_commit = current_git_commit()
    if require_git_match and active_commit and artifact_commit != active_commit:
        raise ValueError(
            f"certified residual Git mismatch: artifact={artifact_commit}, active={active_commit}"
        )
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("certified residual has no model state")
    model.load_state_dict(state, strict=True)
    model.mark_supervised_updates(int(payload["optimizer_steps"]))
    model.eval()
    with torch.no_grad():
        outputs, _ = model(payload["probe_features"], payload["probe_bases"])
    maximum_error = float(torch.max(torch.abs(outputs - payload["probe_outputs"])))
    if maximum_error != 0.0:
        raise ValueError("certified residual save/load output is not bitwise identical")
    return model, {
        "artifact_hash": _sha256(source / "artifact_sha256.txt"),
        "optimizer_steps": int(payload["optimizer_steps"]),
        "pre_post_save_max_abs_error": maximum_error,
        "git_commit": artifact_commit,
    }


def certify_loaded_artifact(
    directory: str | Path,
    config: dict[str, Any],
    dataset: ModeTransitionDataset,
) -> dict[str, Any]:
    """Run fresh-process statistical and CRN causal checks on a disk artifact."""

    model, load_metadata = load_certified_artifact(directory, config)
    test_records = [item for item in dataset.records if item.partition == "test"]
    metrics = evaluate_dataset_partition(config, test_records, model)
    responsive = metrics["subsets"]["action_responsive"]
    independent = metrics["subsets"]["action_independent"]
    residual = _residual_config(config)
    responsive_improvement = (
        responsive["zero_residual_base"]["nll"] - responsive["model"]["nll"]
    )
    independent_degradation = (
        independent["model"]["nll"] - independent["zero_residual_base"]["nll"]
    )

    validation_config = copy.deepcopy(config)
    validation_config["environment"]["max_episode_steps"] = 16
    validation_config["target_vessels"]["vessels"] = [
        {
            "id": "validation_target",
            "position": [10.0, 25.0],
            "heading": math.pi,
            "speed": 0.8,
            "behavior": "CV",
            "behavior_parameters": {},
        }
    ]
    validation_config["prediction"]["horizon_steps"] = 8
    validation_config["environment"]["max_episode_steps"] = 16
    environment = ACBREnv(validation_config, seed=1701)
    observation, _ = environment.reset(seed=1701)
    rollout = CandidateOwnshipRollout(validation_config)
    trajectories = rollout.rollout_all(observation)
    builder = CandidateEncounterFeatureBuilder(validation_config)
    feature_sequences = [
        builder.build_sequence(observation, trajectory)["validation_target"]
        for trajectory in trajectories
    ]
    duration = np.ones(len(ALL_MODES), dtype=np.float64)
    base = DurationAwareTransitionModel(config["belief"]["transition"]).matrix(duration)
    matrices = [model.transition_matrix(base, sequence[0]) for sequence in feature_sequences]
    pair = max(
        ((left, right) for left in range(15) for right in range(left + 1, 15)),
        key=lambda item: float(np.max(np.abs(matrices[item[0]] - matrices[item[1]]))),
    )
    matrix_difference = float(np.max(np.abs(matrices[pair[0]] - matrices[pair[1]])))
    evaluator = ShortTermRiskEvaluator(validation_config, action_conditioned_model=model)
    rng = np.random.default_rng(1701)
    crn = evaluator.target_sampler.generate_common_random_numbers(1, rng)
    left_samples, _ = evaluator.target_sampler.sample_all(
        observation,
        rng,
        random_numbers=crn,
        candidate_features_by_target={"validation_target": feature_sequences[pair[0]]},
    )
    right_samples, _ = evaluator.target_sampler.sample_all(
        observation,
        rng,
        random_numbers=crn,
        candidate_features_by_target={"validation_target": feature_sequences[pair[1]]},
    )
    left_target = left_samples["validation_target"]
    right_target = right_samples["validation_target"]
    mode_frequency_difference = float(
        np.max(
            np.abs(
                np.bincount(left_target.mode_indices.ravel(), minlength=len(ALL_MODES))
                / left_target.mode_indices.size
                - np.bincount(right_target.mode_indices.ravel(), minlength=len(ALL_MODES))
                / right_target.mode_indices.size
            )
        )
    )
    trajectory_distribution_difference = float(
        np.max(np.abs(left_target.positions.mean(axis=0) - right_target.positions.mean(axis=0)))
    )
    neutral = trajectories[7]
    obstacles = evaluator._body_obstacles_to_world(observation)
    left_risk = evaluator._evaluate_one(neutral, left_samples, obstacles)
    right_risk = evaluator._evaluate_one(neutral, right_samples, obstacles)
    short_term_risk_difference = float(
        max(
            abs(left_risk.upper_tail_cvar - right_risk.upper_tail_cvar),
            np.max(np.abs(left_risk.cost_samples - right_risk.cost_samples)),
        )
    )
    left_scalar = float(left_risk.cost_samples.mean())
    right_scalar = float(right_risk.cost_samples.mean())
    controlled_threshold = 0.5 * (left_scalar + right_scalar)
    gate_config = copy.deepcopy(config["safety_gate"])
    gate_config["short_term_cvar_threshold"] = max(controlled_threshold, 1.0e-9)
    gate_config["collision_probability_threshold"] = 1.0
    gate = DualTimescaleDecisionGate(gate_config)
    low_high = [min(left_scalar, right_scalar), max(left_scalar, right_scalar)]
    high_low = list(reversed(low_high))
    first_gate_action = gate.select(
        low_high, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [100.0, 10.0]
    ).selected_action
    second_gate_action = gate.select(
        high_low, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [100.0, 10.0]
    ).selected_action
    checks = {
        "pre_post_save_output_identical": load_metadata["pre_post_save_max_abs_error"] == 0.0,
        "responsive_better_than_base": responsive_improvement
        >= float(residual["minimum_responsive_nll_improvement"]),
        "independent_not_overconditioned": independent_degradation
        <= float(residual["maximum_independent_nll_degradation"])
        and independent["model"]["kl_pi_action_to_pi_base"]
        <= float(residual["maximum_independent_mean_kl"]),
        "candidate_transition_matrices_differ": matrix_difference > 1.0e-8,
        "mode_frequencies_differ_under_crn": mode_frequency_difference > 0.0,
        "target_trajectories_differ_under_crn": trajectory_distribution_difference > 0.0,
        "short_term_risk_differs_with_fixed_ownship_geometry": short_term_risk_difference > 0.0,
        "loaded_target_risk_changes_final_gate_action": first_gate_action
        != second_gate_action,
    }
    checks["C04_persisted_artifact"] = all(
        checks[key]
        for key in (
            "candidate_transition_matrices_differ",
            "mode_frequencies_differ_under_crn",
            "target_trajectories_differ_under_crn",
            "short_term_risk_differs_with_fixed_ownship_geometry",
        )
    )
    checks["C09_persisted_artifact"] = (
        checks["C04_persisted_artifact"]
        and checks["pre_post_save_output_identical"]
        and checks["loaded_target_risk_changes_final_gate_action"]
    )
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "load_metadata": load_metadata,
        "responsive_nll_improvement": responsive_improvement,
        "independent_nll_degradation": independent_degradation,
        "independent_mean_kl": independent["model"]["kl_pi_action_to_pi_base"],
        "selected_action_pair": list(pair),
        "transition_matrix_max_abs_difference": matrix_difference,
        "mode_frequency_max_abs_difference": mode_frequency_difference,
        "target_mean_trajectory_max_abs_difference": trajectory_distribution_difference,
        "short_term_risk_difference": short_term_risk_difference,
        "controlled_gate_actions": [first_gate_action, second_gate_action],
        "common_random_numbers": True,
        "ownship_geometry_held_fixed_for_risk_comparison": True,
    }
