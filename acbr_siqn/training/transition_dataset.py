"""Versioned explicit labels for action-conditioned mode transitions."""

from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
    CandidateEncounterFeatures,
)
from acbr_siqn.belief.mode_definitions import ManeuverMode
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.evaluation.oracle import OracleSnapshotProvider
from acbr_siqn.evaluation.scenario_suite import CanonicalScenarioSuite
from acbr_siqn.policy.decision_gate import Phase5DecisionCoordinator
from acbr_siqn.policy.model import Phase2Policy, build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.risk.candidate_features import CandidateEncounterFeatureBuilder
from acbr_siqn.risk.candidate_rollout import CandidateOwnshipRollout
from acbr_siqn.utils.seeding import seed_everything


MODE_TRANSITION_DATASET_VERSION = 3
MODE_TRANSITION_LABEL_SOURCE = "simulator_kinematic_command"


class ModeTransitionDatasetVersionError(ValueError):
    """Raised when mode-transition records cannot be interpreted safely."""


@dataclass(frozen=True)
class ModeTransitionRecord:
    """One explicit supervised transition for one visible target vessel."""

    scenario_id: str
    partition: str
    seed: int
    episode_index: int
    environment_step: int
    target_id: str
    requested_action_index: int
    action_index: int
    applied_longitudinal_command: float
    applied_yaw_rate_command: float
    candidate_features: CandidateEncounterFeatures
    source_mode: ManeuverMode
    next_mode: ManeuverMode
    source_duration: int
    behavior_family: str = "legacy_unspecified"
    responsiveness: str = "action_independent"
    trajectory_id: str = "legacy"
    alignment_status: str = "aligned"

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.target_id:
            raise ValueError("transition scenario_id and target_id cannot be empty")
        if self.partition not in {"train", "validation", "test", "test_unseen"}:
            raise ValueError("transition partition is invalid")
        if self.episode_index < 0 or self.environment_step < 0:
            raise ValueError("transition episode/step indices must be non-negative")
        if not 0 <= self.requested_action_index < 15:
            raise ValueError("requested action index must lie in [0, 15)")
        if not 0 <= self.action_index < 15:
            raise ValueError("executed action index must lie in [0, 15)")
        if not np.isfinite(
            (self.applied_longitudinal_command, self.applied_yaw_rate_command)
        ).all():
            raise ValueError("applied transition commands must be finite")
        if self.candidate_features.target_id != self.target_id:
            raise ValueError("candidate feature target_id must match the record")
        if int(self.candidate_features.resolved_action_id) != self.action_index:
            raise ValueError(
                "residual feature action must equal the environment executed action"
            )
        if not np.isclose(
            self.candidate_features.ownship_speed_command,
            self.applied_longitudinal_command,
        ) or not np.isclose(
            self.candidate_features.ownship_yaw_rate_command,
            self.applied_yaw_rate_command,
        ):
            raise ValueError(
                "candidate features must contain the actually applied commands"
            )
        if not isinstance(self.source_mode, ManeuverMode) or not isinstance(
            self.next_mode, ManeuverMode
        ):
            raise TypeError("transition labels must use ManeuverMode")
        if self.source_duration < 1:
            raise ValueError("transition source_duration must be at least one")
        if not self.behavior_family or not self.trajectory_id:
            raise ValueError("behavior_family and trajectory_id cannot be empty")
        if self.responsiveness not in {
            "action_responsive",
            "action_independent",
        }:
            raise ValueError("transition responsiveness is invalid")
        if self.alignment_status != "aligned":
            raise ValueError("misaligned residual samples must be rejected")

    @property
    def requested_action_id(self) -> int:
        """Requested action provenance; never used as a residual input."""

        return self.requested_action_index

    @property
    def resolved_action_id(self) -> int:
        """Environment-resolved action used by the residual input."""

        return self.action_index

    @property
    def executed_speed_command(self) -> float:
        """Actually applied, rate-limited longitudinal command."""

        return self.applied_longitudinal_command

    @property
    def executed_yaw_rate_command(self) -> float:
        """Actually applied, rate-limited yaw-rate command."""

        return self.applied_yaw_rate_command


@dataclass(frozen=True)
class ModeTransitionDataset:
    """Serializable explicit interaction records with provenance metadata."""

    records: tuple[ModeTransitionRecord, ...]
    resolved_config: dict[str, Any]
    seeds: tuple[int, ...]
    scenario_ids: tuple[str, ...]
    label_source: str = MODE_TRANSITION_LABEL_SOURCE
    version: int = MODE_TRANSITION_DATASET_VERSION

    def __post_init__(self) -> None:
        if self.version != MODE_TRANSITION_DATASET_VERSION:
            raise ModeTransitionDatasetVersionError(
                f"mode-transition dataset version {self.version!r} is incompatible; "
                f"expected {MODE_TRANSITION_DATASET_VERSION}"
            )
        if self.label_source != MODE_TRANSITION_LABEL_SOURCE:
            raise ValueError("mode-transition dataset label source is unsupported")
        if not self.records:
            raise ValueError("mode-transition dataset must contain at least one record")
        if not self.seeds or not self.scenario_ids:
            raise ValueError("mode-transition dataset provenance cannot be empty")

    def state_dict(self) -> dict[str, object]:
        """Return a versioned serializable dataset state."""

        return {
            "dataset_type": "action_conditioned_mode_transition",
            "version": self.version,
            "label_source": self.label_source,
            "resolved_config": copy.deepcopy(self.resolved_config),
            "seeds": list(self.seeds),
            "scenario_ids": list(self.scenario_ids),
            "records": list(self.records),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "ModeTransitionDataset":
        """Restore a dataset or reject an incompatible schema."""

        if state.get("dataset_type") != "action_conditioned_mode_transition":
            raise ModeTransitionDatasetVersionError(
                "serialized file is not an action-conditioned transition dataset"
            )
        version = state.get("version")
        if version != MODE_TRANSITION_DATASET_VERSION:
            raise ModeTransitionDatasetVersionError(
                f"mode-transition dataset version {version!r} is incompatible; "
                f"expected {MODE_TRANSITION_DATASET_VERSION}"
            )
        records = state.get("records")
        resolved_config = state.get("resolved_config")
        if not isinstance(records, list) or not all(
            isinstance(item, ModeTransitionRecord) for item in records
        ):
            raise ValueError("serialized mode-transition records are invalid")
        if not isinstance(resolved_config, dict):
            raise ValueError("serialized mode-transition config is invalid")
        return cls(
            records=tuple(records),
            resolved_config=copy.deepcopy(resolved_config),
            seeds=tuple(int(item) for item in state.get("seeds", [])),
            scenario_ids=tuple(str(item) for item in state.get("scenario_ids", [])),
            label_source=str(state.get("label_source")),
            version=int(version),
        )

    def save(self, path: str | Path) -> None:
        """Persist the local versioned dataset."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            pickle.dump(self.state_dict(), stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "ModeTransitionDataset":
        """Load a local dataset with strict root/schema validation."""

        with Path(path).open("rb") as stream:
            state = pickle.load(stream)
        if not isinstance(state, dict):
            raise ValueError("serialized mode-transition dataset root must be a dict")
        return cls.from_state_dict(state)


class ModeTransitionDatasetCollector:
    """Collect simulator-labeled transitions without exposing labels to policy."""

    def __init__(
        self,
        config: dict[str, Any],
        policy: Phase2Policy | None = None,
        action_conditioned_model: ActionConditionedTransitionResidual | None = None,
        device: str = "cpu",
    ):
        self.config = copy.deepcopy(config)
        self.device = device
        seed_everything(int(config["training"]["seed"]))
        self.tensorizer = SceneTensorizer(config["observation"])
        self.policy = (
            build_phase2_policy(config, self.tensorizer)
            if policy is None
            else policy
        )
        self.action_conditioned_model = (
            ActionConditionedTransitionResidual(
                config["belief"]["action_conditioned_residual"]
            )
            if action_conditioned_model is None
            else action_conditioned_model
        )
        self.suite = CanonicalScenarioSuite(config)

    def collect(
        self,
        scenario_ids: Iterable[str],
        seeds: Iterable[int],
        episodes_per_scenario: int = 1,
    ) -> ModeTransitionDataset:
        """Collect only train-partition labels through gated ownship decisions."""

        requested_ids = tuple(dict.fromkeys(str(item) for item in scenario_ids))
        requested_seeds = tuple(int(item) for item in seeds)
        if not requested_ids or not requested_seeds:
            raise ValueError("transition collection requires scenarios and seeds")
        if episodes_per_scenario <= 0:
            raise ValueError("episodes_per_scenario must be positive")
        definitions = self.suite.select(requested_ids)
        found_ids = {definition.scenario_id for definition in definitions}
        missing = sorted(set(requested_ids) - found_ids)
        if missing:
            raise KeyError(f"unknown transition-data scenarios: {missing}")
        non_train = [
            definition.scenario_id
            for definition in definitions
            if definition.partition != "train"
        ]
        if non_train:
            raise ValueError(
                "transition residual training data must use only train-partition "
                f"scenarios: {non_train}"
            )

        records: list[ModeTransitionRecord] = []
        for definition in definitions:
            for seed in requested_seeds:
                for episode_index in range(int(episodes_per_scenario)):
                    episode_seed = seed + 1_000_003 * episode_index
                    scenario_config = self.suite.build_config(
                        definition, episode_seed, oracle=True
                    )
                    actual_seed = int(scenario_config["training"]["seed"])
                    environment = ACBREnv(scenario_config, seed=actual_seed)
                    observation, _ = environment.reset(seed=actual_seed)
                    oracle = OracleSnapshotProvider(environment)
                    coordinator = Phase5DecisionCoordinator(
                        scenario_config,
                        self.policy,
                        self.tensorizer,
                        device=self.device,
                        action_conditioned_model=self.action_conditioned_model,
                    )
                    rollout = CandidateOwnshipRollout(scenario_config)
                    feature_builder = CandidateEncounterFeatureBuilder(
                        scenario_config
                    )
                    done = False
                    while not done:
                        source_states = {
                            item.target_id: item for item in oracle.snapshot()
                        }
                        step_index = int(environment.episode_step)
                        decision = coordinator.decide(
                            observation,
                            seed=actual_seed + step_index,
                        )
                        requested_action = int(decision.gate.selected_action)
                        phase_overrides = {
                            context.assessment.target_id: context.phase
                            for context in decision.rule_contexts
                        }
                        result = environment.step(
                            requested_action,
                            emergency_redecision=decision.emergency,
                        )
                        executed = result.info.action
                        trajectory = rollout.rollout(
                            observation,
                            executed.selected_index,
                            current_longitudinal_command=(
                                executed.previous_longitudinal_command
                            ),
                            current_yaw_rate_command=(
                                executed.previous_yaw_rate_command
                            ),
                        )
                        candidate_features = feature_builder.build(
                            observation,
                            trajectory,
                            phase_overrides=phase_overrides,
                            command_override=(
                                executed.applied_longitudinal_command,
                                executed.applied_yaw_rate_command,
                            ),
                        )
                        next_states = {
                            item.target_id: item for item in oracle.snapshot()
                        }
                        for target_id, features in candidate_features.items():
                            source = source_states.get(target_id)
                            destination = next_states.get(target_id)
                            if source is None or destination is None:
                                raise RuntimeError(
                                    "oracle transition is missing a visible target"
                                )
                            records.append(
                                ModeTransitionRecord(
                                    scenario_id=definition.scenario_id,
                                    partition=definition.partition,
                                    seed=actual_seed,
                                    episode_index=episode_index,
                                    environment_step=step_index,
                                    target_id=target_id,
                                    requested_action_index=requested_action,
                                    action_index=executed.selected_index,
                                    applied_longitudinal_command=(
                                        executed.applied_longitudinal_command
                                    ),
                                    applied_yaw_rate_command=(
                                        executed.applied_yaw_rate_command
                                    ),
                                    candidate_features=features,
                                    source_mode=source.maneuver_mode,
                                    next_mode=destination.maneuver_mode,
                                    source_duration=source.mode_duration,
                                    behavior_family=next(
                                        family
                                        for vessel_id, family in result.info.target_behaviors
                                        if vessel_id == target_id
                                    ),
                                    responsiveness="action_independent",
                                    trajectory_id=(
                                        f"{definition.scenario_id}:{actual_seed}:"
                                        f"{episode_index}"
                                    ),
                                )
                            )
                        observation = result.observation
                        done = bool(result.terminated or result.truncated)

        return ModeTransitionDataset(
            records=tuple(records),
            resolved_config=copy.deepcopy(self.config),
            seeds=requested_seeds,
            scenario_ids=requested_ids,
        )
