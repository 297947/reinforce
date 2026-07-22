"""Seeded configuration-driven Phase 1 scenario generation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from acbr_siqn.environment.ego_vessel import EgoVessel
from acbr_siqn.environment.target_vessel import TargetVessel


@dataclass(frozen=True)
class StaticObstacle:
    """Circular static obstacle."""

    x: float
    y: float
    radius: float


@dataclass
class Scenario:
    """Fresh mutable vessels and immutable environmental geometry."""

    ownship: EgoVessel
    targets: list[TargetVessel]
    obstacles: tuple[StaticObstacle, ...]
    current: np.ndarray


class ScenarioGenerator:
    """Build deterministic scenarios with optional seeded position jitter."""

    def __init__(self, config: dict[str, Any], seed: int):
        self.config = config
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def reseed(self, seed: int) -> None:
        """Reset the generator sequence."""

        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def generate(self) -> Scenario:
        """Create a new independent ownship and target set."""

        environment = self.config["environment"]
        jitter = float(environment.get("spawn_jitter", 0.0))
        ownship_config = copy.deepcopy(self.config["ownship"])
        if jitter > 0.0:
            ownship_config["start"] = (
                np.asarray(ownship_config["start"], dtype=np.float64)
                + self.rng.uniform(-jitter, jitter, size=2)
            ).tolist()
        ownship = EgoVessel.from_config(ownship_config)

        shared_target_config = self.config["target_vessels"]
        targets: list[TargetVessel] = []
        for source in shared_target_config["vessels"]:
            vessel_config = copy.deepcopy(source)
            if jitter > 0.0:
                vessel_config["position"] = (
                    np.asarray(vessel_config["position"], dtype=np.float64)
                    + self.rng.uniform(-jitter, jitter, size=2)
                ).tolist()
            target = TargetVessel.from_config(shared_target_config, vessel_config)
            target.behavior.reset()
            targets.append(target)

        obstacles = tuple(
            StaticObstacle(
                x=float(item["position"][0]),
                y=float(item["position"][1]),
                radius=float(item["radius"]),
            )
            for item in environment.get("static_obstacles", [])
        )
        current = np.asarray(environment["current"], dtype=np.float64)
        for target in targets:
            target.record_history(current)
        return Scenario(ownship, targets, obstacles, current)
