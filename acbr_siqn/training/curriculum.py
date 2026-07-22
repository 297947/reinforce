"""Configuration-driven Phase 7 mixed-traffic curriculum scheduling."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from acbr_siqn.environment.target_behaviors import TargetBehaviorKind


@dataclass(frozen=True)
class CurriculumStage:
    """One deterministic curriculum stage selected by environment step."""

    name: str
    start_step: int
    target_count: int
    behavior_families: tuple[str, ...]
    spawn_jitter: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("curriculum stage name cannot be empty")
        if self.start_step < 0 or self.target_count <= 0:
            raise ValueError("curriculum steps/count must be non-negative/positive")
        if not self.behavior_families:
            raise ValueError("curriculum stage requires behavior families")
        if self.spawn_jitter < 0.0:
            raise ValueError("curriculum spawn_jitter must be non-negative")


class CurriculumSchedule:
    """Resolve and apply ordered stages without changing the source config."""

    def __init__(self, config: dict[str, Any]):
        if config.get("enabled") is not True:
            raise ValueError("Phase 7 curriculum must be enabled")
        self.stages = tuple(
            CurriculumStage(
                name=str(item["name"]),
                start_step=int(item["start_step"]),
                target_count=int(item["target_count"]),
                behavior_families=tuple(str(value) for value in item["behavior_families"]),
                spawn_jitter=float(item["spawn_jitter"]),
            )
            for item in config["stages"]
        )
        if not self.stages or self.stages[0].start_step != 0:
            raise ValueError("curriculum must begin at step zero")
        starts = [stage.start_step for stage in self.stages]
        names = [stage.name for stage in self.stages]
        if starts != sorted(starts) or len(starts) != len(set(starts)):
            raise ValueError("curriculum stage start steps must be unique and ordered")
        if len(names) != len(set(names)):
            raise ValueError("curriculum stage names must be unique")
        allowed = {item.value for item in TargetBehaviorKind}
        for stage in self.stages:
            unknown = set(stage.behavior_families).difference(allowed)
            if unknown:
                raise ValueError(f"unknown curriculum behavior families: {sorted(unknown)}")

    def stage_for_step(self, environment_step: int) -> CurriculumStage:
        """Return the last stage whose boundary is not greater than the step."""

        if environment_step < 0:
            raise ValueError("environment_step must be non-negative")
        eligible = [
            stage for stage in self.stages if stage.start_step <= environment_step
        ]
        return eligible[-1]

    def apply(
        self,
        base_config: dict[str, Any],
        environment_step: int,
        seed: int,
    ) -> dict[str, Any]:
        """Return a deterministic stage-resolved environment configuration."""

        stage = self.stage_for_step(environment_step)
        resolved = copy.deepcopy(base_config)
        candidates = [
            vessel
            for vessel in resolved["target_vessels"]["vessels"]
            if vessel["behavior"] in stage.behavior_families
        ]
        if len(candidates) < stage.target_count:
            raise ValueError(
                f"curriculum stage {stage.name!r} needs {stage.target_count} "
                f"configured vessels but found {len(candidates)}"
            )
        rng = np.random.default_rng(int(seed) + int(environment_step))
        indices = rng.choice(
            len(candidates), size=stage.target_count, replace=False
        )
        resolved["target_vessels"]["vessels"] = [
            copy.deepcopy(candidates[int(index)]) for index in sorted(indices)
        ]
        resolved["environment"]["spawn_jitter"] = stage.spawn_jitter
        resolved["training"]["active_curriculum_stage"] = stage.name
        resolved["training"]["seed"] = int(seed)
        return resolved
