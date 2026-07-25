"""Configuration-driven maritime evaluation scenarios for TMI-IQN."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScenarioDefinition:
    scenario_id: str
    category: str
    description: str
    targets: tuple[dict[str, Any], ...]
    maneuver_step: int | None = None
    ownship: dict[str, Any] | None = None
    max_steps: int = 80


def _target(
    target_id: str,
    position: tuple[float, float],
    heading: float,
    speed: float,
    behavior: str = "CV",
    **parameters: Any,
) -> dict[str, Any]:
    return {
        "id": target_id,
        "position": list(position),
        "heading": heading,
        "speed": speed,
        "behavior": behavior,
        "behavior_parameters": parameters,
    }


def scenario_catalog() -> tuple[ScenarioDefinition, ...]:
    """Return conventional, sudden, unseen, far-range and multi-target suites."""

    pi = 3.141592653589793
    return (
        ScenarioDefinition("constant_head_on", "conventional", "Constant-speed head-on", (_target("ts", (30, 25), pi, 1.0),)),
        ScenarioDefinition("normal_crossing", "conventional", "Normal starboard crossing", (_target("ts", (20, 10), pi / 2, 1.0, "COLREGS_COMPLIANT"),)),
        ScenarioDefinition("normal_overtaking", "conventional", "Ownship overtakes a slower target", (_target("ts", (17, 25), 0.0, 0.6),)),
        ScenarioDefinition("stable_multi_target", "conventional", "Multiple stable target vessels", (_target("left", (22, 12), pi / 2, 0.9), _target("right", (25, 38), -pi / 2, 0.8), _target("ahead", (32, 25), pi, 0.8))),
        ScenarioDefinition("sudden_turn_toward", "sudden_dangerous", "Target suddenly turns toward ownship", (_target("ts", (20, 12), pi / 2, 1.0, "SUDDEN_SWITCH", switch_step=6, after_behavior="CT_LEFT"),), 6),
        ScenarioDefinition("sudden_accelerate_approach", "sudden_dangerous", "Target suddenly accelerates while approaching", (_target("ts", (28, 25), pi, 0.5, "SUDDEN_SWITCH", switch_step=6, after_behavior="CA_POSITIVE"),), 6),
        ScenarioDefinition("sudden_restore_course", "sudden_dangerous", "Avoiding target restores its course through oscillatory switch", (_target("ts", (20, 10), pi / 2, 1.0, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.01, yaw_frequency=0.35),), 8),
        ScenarioDefinition("immediate_reverse_turn", "sudden_dangerous", "Target reverses its turn shortly after maneuvering", (_target("ts", (21, 12), pi / 2, 1.0, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.01, yaw_frequency=0.7),), 5),
        ScenarioDefinition("one_dangerous_among_many", "sudden_dangerous", "One target maneuvers dangerously among stable traffic", (_target("risk", (20, 12), pi / 2, 1.0, "SUDDEN_SWITCH", switch_step=6, after_behavior="CT_LEFT"), _target("stable_a", (32, 32), -pi / 2, 0.7), _target("stable_b", (35, 18), pi / 2, 0.7)), 6),
        ScenarioDefinition("sudden_turn_away", "sudden_safe", "Target suddenly turns away", (_target("ts", (20, 12), pi / 2, 1.0, "SUDDEN_SWITCH", switch_step=6, after_behavior="CT_RIGHT"),), 6),
        ScenarioDefinition("sudden_decelerate", "sudden_safe", "Target suddenly decelerates", (_target("ts", (25, 25), pi, 1.2, "SUDDEN_SWITCH", switch_step=6, after_behavior="CA_NEGATIVE"),), 6),
        ScenarioDefinition("sudden_stop", "sudden_safe", "Target decelerates toward a stop and ceases closing", (_target("ts", (24, 25), pi, 0.8, "SUDDEN_SWITCH", switch_step=4, after_behavior="CA_NEGATIVE"),), 4),
        ScenarioDefinition("turn_then_depart", "sudden_safe", "Target changes course and rapidly departs", (_target("ts", (18, 12), pi / 2, 1.2, "SUDDEN_SWITCH", switch_step=5, after_behavior="CT_RIGHT"),), 5),
        ScenarioDefinition("unseen_snaking", "unseen", "Continuous snaking maneuver", (_target("ts", (22, 12), pi / 2, 1.0, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.03, yaw_frequency=0.45),), 1),
        ScenarioDefinition("unseen_stop_go", "unseen", "Alternating stop and go", (_target("ts", (27, 25), pi, 0.9, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.5, yaw_frequency=0.01),), 1),
        ScenarioDefinition("unseen_left_right", "unseen", "Repeated left/right reversal", (_target("ts", (21, 12), pi / 2, 1.0, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.01, yaw_frequency=0.8),), 1),
        ScenarioDefinition("unseen_random_turns", "unseen", "Multi-frequency unseen turns", (_target("ts", (22, 12), pi / 2, 1.0, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.31, yaw_frequency=0.17),), 1),
        ScenarioDefinition("unseen_accel_turn", "unseen", "Sequential acceleration and turning", (_target("ts", (24, 12), pi / 2, 0.8, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.31, yaw_frequency=0.4),), 1),
        ScenarioDefinition("cooperative_to_noncooperative", "unseen", "Delayed/non-cooperative behavior switch", (_target("ts", (20, 10), pi / 2, 1.0, "NON_COOPERATIVE"),), 5),
        ScenarioDefinition("far_snaking", "far_anomaly", "Snaking outside activation distance", (_target("ts", (38, 8), pi / 2, 0.8, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.03, yaw_frequency=0.5),), 1),
        ScenarioDefinition("far_frequent_turn", "far_anomaly", "Frequent turns outside activation distance", (_target("ts", (40, 40), pi, 0.8, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.01, yaw_frequency=0.9),), 1),
        ScenarioDefinition("far_accel_decel", "far_anomaly", "Acceleration/deceleration outside activation distance", (_target("ts", (40, 10), pi / 2, 0.8, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.7, yaw_frequency=0.01),), 1),
        ScenarioDefinition("far_stop_go", "far_anomaly", "Stop/go outside activation distance", (_target("ts", (42, 25), pi, 0.7, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.5, yaw_frequency=0.01),), 1),
        ScenarioDefinition("bilateral_approach", "multi_target", "Two moderate threats approach from both sides", (_target("left", (20, 10), pi / 2, 0.9), _target("right", (23, 40), -pi / 2, 0.9))),
        ScenarioDefinition("secondary_after_primary", "multi_target", "Secondary threat remains after primary clears", (_target("primary", (18, 12), pi / 2, 1.0, "SUDDEN_SWITCH", switch_step=6, after_behavior="CT_RIGHT"), _target("secondary", (30, 35), -pi / 2, 0.8)), 6),
        ScenarioDefinition("frequent_risk_ranking", "multi_target", "Target risk ranking changes repeatedly", (_target("a", (20, 12), pi / 2, 0.8, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.4, yaw_frequency=0.3), _target("b", (24, 38), -pi / 2, 0.8, "UNSEEN_TEST_BEHAVIOR", acceleration_frequency=0.3, yaw_frequency=0.45)), 1),
        ScenarioDefinition("compressed_channel", "multi_target", "Multiple vessels compress the feasible channel", (_target("a", (18, 19), 0.0, 0.4), _target("b", (18, 31), 0.0, 0.4), _target("c", (28, 18), pi, 0.5), _target("d", (28, 32), pi, 0.5))),
    )


def select_scenarios(name: str) -> tuple[ScenarioDefinition, ...]:
    """Select a named category, one ID, or the complete suite."""

    catalog = scenario_catalog()
    if name == "all":
        return catalog
    selected = tuple(
        item for item in catalog if item.category == name or item.scenario_id == name
    )
    if not selected:
        categories = sorted({item.category for item in catalog})
        raise ValueError(
            f"unknown scenario set {name!r}; use all, one ID, or {categories}"
        )
    return selected


def apply_scenario(
    environment_config: dict[str, Any], scenario: ScenarioDefinition
) -> dict[str, Any]:
    """Return an isolated environment configuration for one scenario."""

    resolved = copy.deepcopy(environment_config)
    resolved["target_vessels"]["vessels"] = [copy.deepcopy(item) for item in scenario.targets]
    resolved["environment"]["max_episode_steps"] = int(scenario.max_steps)
    resolved["environment"]["spawn_jitter"] = 0.0
    if scenario.ownship is not None:
        resolved["ownship"].update(copy.deepcopy(scenario.ownship))
    return resolved
