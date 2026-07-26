"""Configuration-driven maritime evaluation scenarios for TMI-IQN."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ScenarioDefinition:
    scenario_id: str
    category: str
    description: str
    targets: tuple[dict[str, Any], ...]
    maneuver_step: int | None = None
    ownship: dict[str, Any] | None = None
    max_steps: int = 80
    scenario_seed: int | None = None
    maneuver_steps: tuple[int, ...] = ()
    mirror: str = "none"
    expected_risk_switch_count: int = 0
    risk_handoff_interval_steps: int | None = None
    pattern: str = "fixed"
    environment_overrides: dict[str, Any] | None = None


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
    if scenario.environment_overrides is not None:
        resolved["environment"].update(copy.deepcopy(scenario.environment_overrides))
    if scenario.ownship is not None:
        resolved["ownship"].update(copy.deepcopy(scenario.ownship))
    return resolved


def _uniform(rng: np.random.Generator, bounds: list[float] | tuple[float, float]) -> float:
    if len(bounds) != 2 or float(bounds[0]) > float(bounds[1]):
        raise ValueError("scenario bounds must be [low, high]")
    return float(rng.uniform(float(bounds[0]), float(bounds[1])))


def _integer(rng: np.random.Generator, bounds: list[int] | tuple[int, int]) -> int:
    if len(bounds) != 2 or int(bounds[0]) > int(bounds[1]):
        raise ValueError("scenario integer bounds must be [low, high]")
    return int(rng.integers(int(bounds[0]), int(bounds[1]) + 1))


def _single_maneuver_target(
    target_id: str,
    position: tuple[float, float],
    heading: float,
    speed: float,
    trigger: int,
    duration: int,
    yaw_fraction: float = 0.0,
    acceleration_fraction: float = 0.0,
) -> dict[str, Any]:
    return _target(
        target_id,
        position,
        heading,
        speed,
        "SINGLE_MANEUVER",
        trigger_step=int(trigger),
        duration_steps=int(duration),
        yaw_rate_fraction=float(np.clip(yaw_fraction, -1.0, 1.0)),
        acceleration_fraction=float(np.clip(acceleration_fraction, -1.0, 1.0)),
    )


def randomize_multitarget_scenario(
    scenario_id: str,
    seed: int,
    settings: dict[str, Any],
) -> ScenarioDefinition:
    """Materialize one unique, reproducible multi-target geometry from a seed."""

    if scenario_id not in {"secondary_after_primary", "frequent_risk_ranking"}:
        raise ValueError(f"unsupported randomized multi-target scenario {scenario_id!r}")
    if scenario_id not in settings:
        raise ValueError(f"missing randomized scenario settings for {scenario_id!r}")
    rng = np.random.default_rng(int(seed))
    common = dict(settings.get("common", {}))
    family = dict(settings[scenario_id])
    mirror_sign = int(rng.choice((-1, 1)))
    mirror = "port_starboard" if mirror_sign > 0 else "starboard_port"
    center_y = float(common["center_y"])
    ownship = {
        "start": [
            _uniform(rng, common["ownship_start_x"]),
            center_y + _uniform(rng, common["ownship_start_y_offset"]),
        ],
        "goal": [
            _uniform(rng, common["ownship_goal_x"]),
            center_y + _uniform(rng, common["ownship_goal_y_offset"]),
        ],
        "heading": _uniform(rng, common["ownship_heading"]),
        "speed": _uniform(rng, common["ownship_speed"]),
    }
    current_scale = float(common.get("current_scale", 0.0))
    environment_overrides = {
        "current": [
            float(rng.uniform(-current_scale, current_scale)),
            float(rng.uniform(-current_scale, current_scale)),
        ]
    }
    duration = _integer(rng, family["maneuver_duration_steps"])
    max_steps = int(family["max_steps"])

    if scenario_id == "secondary_after_primary":
        trigger_a = _integer(rng, family["primary_release_step"])
        handoff = _integer(rng, family["handoff_interval_steps"])
        trigger_b = trigger_a + handoff
        lateral_a = _uniform(rng, family["primary_lateral_offset"])
        lateral_b = _uniform(rng, family["secondary_lateral_offset"])
        primary_heading = -mirror_sign * np.pi / 2.0 + _uniform(
            rng, family["heading_jitter"]
        )
        secondary_heading = mirror_sign * np.pi / 2.0 + _uniform(
            rng, family["heading_jitter"]
        )
        primary = _single_maneuver_target(
            "primary",
            (
                _uniform(rng, family["primary_x"]),
                center_y + mirror_sign * lateral_a,
            ),
            primary_heading,
            _uniform(rng, family["primary_speed"]),
            trigger_a,
            duration,
            yaw_fraction=mirror_sign * _uniform(rng, family["release_yaw_fraction"]),
        )
        mode = str(rng.choice(tuple(family["secondary_modes"])))
        secondary_position = (
            _uniform(rng, family["secondary_x"]),
            center_y - mirror_sign * lateral_b,
        )
        secondary_speed = _uniform(rng, family["secondary_speed"])
        if mode == "stable":
            secondary = _target(
                "secondary", secondary_position, secondary_heading, secondary_speed
            )
            maneuver_steps = (trigger_a,)
        elif mode == "turn_toward":
            secondary = _single_maneuver_target(
                "secondary",
                secondary_position,
                secondary_heading,
                secondary_speed,
                trigger_b,
                duration,
                yaw_fraction=mirror_sign
                * _uniform(rng, family["secondary_turn_fraction"]),
            )
            maneuver_steps = (trigger_a, trigger_b)
        elif mode == "accelerate":
            secondary = _single_maneuver_target(
                "secondary",
                secondary_position,
                secondary_heading,
                secondary_speed,
                trigger_b,
                duration,
                acceleration_fraction=_uniform(
                    rng, family["secondary_acceleration_fraction"]
                ),
            )
            maneuver_steps = (trigger_a, trigger_b)
        else:
            raise ValueError(f"unsupported secondary handoff mode {mode!r}")
        return ScenarioDefinition(
            scenario_id=scenario_id,
            category="multi_target",
            description="Randomized primary-clearance and secondary-threat handoff",
            targets=(primary, secondary),
            maneuver_step=trigger_a,
            ownship=ownship,
            max_steps=max_steps,
            scenario_seed=int(seed),
            maneuver_steps=maneuver_steps,
            mirror=mirror,
            expected_risk_switch_count=1,
            risk_handoff_interval_steps=handoff,
            pattern=mode,
            environment_overrides=environment_overrides,
        )

    patterns = tuple(family["patterns"])
    pattern = str(patterns[int(seed) % len(patterns)])
    target_count = _integer(rng, family["target_count"])
    if pattern in {"dominant", "close_same_action", "close_switch", "one_switch"}:
        target_count = 2
    switch_count_by_pattern = {
        "dominant": 0,
        "close_same_action": 1,
        "close_switch": 1,
        "one_switch": 1,
        "multi_switch": _integer(rng, family["multi_switch_count"]),
        "ranking_no_action": _integer(rng, family["multi_switch_count"]),
        "ranking_replan": _integer(rng, family["multi_switch_count"]),
    }
    if pattern not in switch_count_by_pattern:
        raise ValueError(f"unsupported risk-ranking pattern {pattern!r}")
    expected_switches = switch_count_by_pattern[pattern]
    first_trigger = _integer(rng, family["first_switch_step"])
    spacing = _integer(rng, family["switch_interval_steps"])
    maneuver_steps = tuple(
        first_trigger + index * spacing for index in range(expected_switches)
    )
    targets: list[dict[str, Any]] = []
    for index in range(target_count):
        side = mirror_sign if index % 2 == 0 else -mirror_sign
        lateral = _uniform(rng, family["lateral_offset"])
        position = (
            _uniform(rng, family["target_x"])
            + index * _uniform(rng, family["longitudinal_spacing"]),
            center_y + side * lateral,
        )
        heading = -side * np.pi / 2.0 + _uniform(rng, family["heading_jitter"])
        speed = _uniform(rng, family["target_speed"])
        if pattern == "dominant":
            if index == 0:
                speed *= float(family["dominant_speed_scale"])
            targets.append(_target(chr(ord("a") + index), position, heading, speed))
            continue
        trigger = (
            maneuver_steps[min(index, len(maneuver_steps) - 1)]
            if maneuver_steps
            else first_trigger
        )
        same_direction = pattern in {"close_same_action", "ranking_no_action"}
        direction = mirror_sign if same_direction else side
        if index % 2 == 0:
            targets.append(
                _single_maneuver_target(
                    chr(ord("a") + index),
                    position,
                    heading,
                    speed,
                    trigger,
                    duration,
                    acceleration_fraction=_uniform(
                        rng, family["acceleration_fraction"]
                    ),
                )
            )
        else:
            targets.append(
                _single_maneuver_target(
                    chr(ord("a") + index),
                    position,
                    heading,
                    speed,
                    trigger,
                    duration,
                    yaw_fraction=direction * _uniform(rng, family["yaw_fraction"]),
                )
            )
    return ScenarioDefinition(
        scenario_id=scenario_id,
        category="multi_target",
        description="Randomized finite risk-ranking changes",
        targets=tuple(targets),
        maneuver_step=(maneuver_steps[0] if maneuver_steps else None),
        ownship=ownship,
        max_steps=max_steps,
        scenario_seed=int(seed),
        maneuver_steps=maneuver_steps,
        mirror=mirror,
        expected_risk_switch_count=expected_switches,
        pattern=pattern,
        environment_overrides=environment_overrides,
    )


def materialize_scenario(
    scenario: ScenarioDefinition,
    seed: int,
    config: dict[str, Any] | None,
) -> ScenarioDefinition:
    """Randomize only configured failure families; preserve every legacy case."""

    settings = {} if config is None else dict(config.get("multitarget_scenarios", {}))
    if scenario.scenario_id in settings:
        return randomize_multitarget_scenario(scenario.scenario_id, seed, settings)
    return scenario
