"""Deterministic canonical scenarios and behavior-family partitions."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class BehaviorFamilySplit:
    """Disjoint mechanism-level train, validation, and unseen-test families."""

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test_unseen: tuple[str, ...]

    def __post_init__(self) -> None:
        groups = (set(self.train), set(self.validation), set(self.test_unseen))
        if any(not group for group in groups):
            raise ValueError("every behavior-family split must be non-empty")
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("behavior-family train/validation/test splits must be disjoint")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "BehaviorFamilySplit":
        return cls(
            train=tuple(str(item) for item in config["train"]),
            validation=tuple(str(item) for item in config["validation"]),
            test_unseen=tuple(str(item) for item in config["test_unseen"]),
        )

    def partition_for(self, behavior_family: str) -> str:
        """Return the mechanism partition for one configured behavior family."""

        if behavior_family in self.train:
            return "train"
        if behavior_family in self.validation:
            return "validation"
        if behavior_family in self.test_unseen:
            return "test_unseen"
        raise ValueError(f"behavior family {behavior_family!r} is not partitioned")


@dataclass(frozen=True)
class ScenarioDefinition:
    """Immutable canonical scenario parsed entirely from configuration."""

    scenario_id: str
    encounter: str
    ownship: dict[str, Any]
    targets: tuple[dict[str, Any], ...]
    static_obstacles: tuple[dict[str, Any], ...]
    current: tuple[float, float]
    max_episode_steps: int
    seed_offset: int
    partition: str

    @property
    def behavior_families(self) -> tuple[str, ...]:
        return tuple(str(target["behavior"]) for target in self.targets)


class CanonicalScenarioSuite:
    """Build canonical configs without trajectory-level random splitting."""

    def __init__(self, base_config: dict[str, Any]):
        self.base_config = copy.deepcopy(base_config)
        evaluation = base_config["evaluation"]
        self.family_split = BehaviorFamilySplit.from_config(
            evaluation["behavior_family_split"]
        )
        definitions: list[ScenarioDefinition] = []
        for source in evaluation["canonical_scenarios"]:
            target_partitions = {
                self.family_split.partition_for(str(target["behavior"]))
                for target in source["targets"]
            }
            if len(target_partitions) != 1:
                raise ValueError(
                    f"scenario {source['id']!r} mixes behavior-family partitions"
                )
            definitions.append(
                ScenarioDefinition(
                    scenario_id=str(source["id"]),
                    encounter=str(source["encounter"]),
                    ownship=copy.deepcopy(source["ownship"]),
                    targets=tuple(copy.deepcopy(source["targets"])),
                    static_obstacles=tuple(
                        copy.deepcopy(source.get("static_obstacles", []))
                    ),
                    current=tuple(float(value) for value in source["current"]),
                    max_episode_steps=int(source["max_episode_steps"]),
                    seed_offset=int(source["seed_offset"]),
                    partition=next(iter(target_partitions)),
                )
            )
        self.definitions = tuple(definitions)
        ids = [item.scenario_id for item in self.definitions]
        if len(ids) != len(set(ids)):
            raise ValueError("canonical scenario ids must be unique")

    def get(self, scenario_id: str) -> ScenarioDefinition:
        """Return one named canonical scenario."""

        for definition in self.definitions:
            if definition.scenario_id == scenario_id:
                return definition
        raise KeyError(f"unknown canonical scenario {scenario_id!r}")

    def select(
        self,
        scenario_ids: Iterable[str] | None = None,
        partition: str | None = None,
    ) -> tuple[ScenarioDefinition, ...]:
        """Select deterministically by configured order, id, and/or partition."""

        selected_ids = None if scenario_ids is None else set(scenario_ids)
        return tuple(
            definition
            for definition in self.definitions
            if (selected_ids is None or definition.scenario_id in selected_ids)
            and (partition is None or definition.partition == partition)
        )

    def build_config(
        self,
        definition: ScenarioDefinition,
        seed: int,
        oracle: bool = False,
    ) -> dict[str, Any]:
        """Return a fresh Phase 7 config for one deterministic episode."""

        resolved = copy.deepcopy(self.base_config)
        resolved["mode"] = "acbr_phase7"
        resolved["ownship"].update(copy.deepcopy(definition.ownship))
        resolved["target_vessels"]["vessels"] = [
            copy.deepcopy(target) for target in definition.targets
        ]
        resolved["environment"]["static_obstacles"] = [
            copy.deepcopy(item) for item in definition.static_obstacles
        ]
        resolved["environment"]["current"] = list(definition.current)
        resolved["environment"]["spawn_jitter"] = 0.0
        episode_step_override = resolved["evaluation"].get(
            "scenario_episode_steps_override"
        )
        resolved["environment"]["max_episode_steps"] = int(
            definition.max_episode_steps
            if episode_step_override is None
            else episode_step_override
        )
        resolved["training"]["seed"] = int(seed) + definition.seed_offset
        resolved["evaluation"]["oracle"] = bool(oracle)
        resolved["evaluation"]["active_scenario_id"] = definition.scenario_id
        resolved["evaluation"]["active_partition"] = definition.partition
        return resolved
