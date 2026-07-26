"""Innovation-focused, method-independent training scenarios and validation."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tmi_iqn.environment import TMIEnv
from tmi_iqn.scenarios import randomize_multitarget_scenario


@dataclass(frozen=True)
class ScenarioMetadata:
    """Auditable metadata for one sampled training episode."""

    scenario_id: str
    scenario_family: str
    encounter_type: str
    target_count: int
    maneuver_type: str
    maneuver_direction: str
    maneuver_is_dangerous: bool
    maneuver_trigger_step: int | None
    maneuver_trigger_time: float | None
    maneuver_magnitude: float
    initial_distance: float
    initial_relative_bearing: float
    initial_relative_speed: float
    potential_conflict_validated: bool = False
    scenario_solvable: bool = False
    scenario_difficulty: str = "A"
    scenario_seed: int | None = None
    mirror: str = "none"
    pattern: str = "primitive"
    maneuver_trigger_steps: tuple[int, ...] = ()
    expected_risk_switch_count: int = 0
    risk_handoff_interval_steps: int | None = None
    estimated_last_safe_response_step: int | None = None
    available_response_steps: int | None = None
    available_response_time: float | None = None
    invalid_geometry: bool = False
    clearly_unsolvable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SampledTrainingScenario:
    """One immutable scenario configuration selected independently of method."""

    metadata: ScenarioMetadata
    ownship: dict[str, Any]
    targets: tuple[dict[str, Any], ...]
    current: tuple[float, float]
    static_obstacles: tuple[dict[str, Any], ...]
    max_steps: int


@dataclass(frozen=True)
class ReferenceRollout:
    collision: bool
    reached_goal: bool
    timeout: bool
    safety_domain_intrusion: bool
    minimum_distance: float
    steps: int
    collision_step: int | None = None


@dataclass(frozen=True)
class ScenarioValidation:
    """Reference-simulation evidence withheld from every learned policy."""

    potential_conflict: bool
    solvable: bool
    maneuver_triggered: bool
    safe_change_improved: bool
    pretrend_steps: int
    neutral: ReferenceRollout
    counterfactual: ReferenceRollout | None
    best_avoidance: ReferenceRollout
    direct_to_goal: ReferenceRollout | None = None
    invalid_geometry: bool = False
    clearly_unsolvable: bool = False
    estimated_last_safe_response_step: int | None = None
    available_response_steps: int | None = None
    available_response_time: float | None = None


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
        "position": [float(position[0]), float(position[1])],
        "heading": float(heading),
        "speed": float(speed),
        "behavior": behavior,
        "behavior_parameters": parameters,
    }


class TrainingScenarioGenerator:
    """Sample configured primitive scenarios using a global-step curriculum."""

    def __init__(self, config: dict[str, Any], seed: int):
        self.config = config
        self.distribution = dict(config["scenario_distribution"])
        self.curriculum = tuple(config["curriculum"]["stages"])
        self.rng = np.random.default_rng(int(seed))
        self.sample_index = 0
        self.manifest_by_stage: dict[str, list[SampledTrainingScenario]] = {}
        manifest = Path(config["scenario_validation"]["manifest_path"])
        if manifest.is_file():
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                scenario = scenario_from_dict(json.loads(line))
                self.manifest_by_stage.setdefault(
                    scenario.metadata.scenario_difficulty, []
                ).append(scenario)

    def stage_for_step(self, global_step: int) -> dict[str, Any]:
        for stage in self.curriculum:
            if int(stage["start_step"]) <= global_step < int(stage["end_step"]):
                return stage
        return self.curriculum[-1]

    def state_dict(self) -> dict[str, Any]:
        """Return the exact sampling state required for deterministic resume."""

        return {
            "sample_index": int(self.sample_index),
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a previously serialized sampling state."""

        if "sample_index" not in state or "rng_state" not in state:
            raise ValueError("scenario generator state is incomplete")
        self.sample_index = int(state["sample_index"])
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])

    def sample(self, global_step: int) -> SampledTrainingScenario:
        stage = self.stage_for_step(global_step)
        candidates = self.manifest_by_stage.get(str(stage["name"]), ())
        if candidates:
            scenario = candidates[int(self.rng.integers(len(candidates)))]
            self.sample_index += 1
            return scenario
        families = dict(self.distribution["families"])
        allowed = set(stage.get("families", families))
        names = [name for name in families if name in allowed]
        probabilities = np.asarray([float(families[name]) for name in names])
        probabilities /= probabilities.sum()
        family = str(self.rng.choice(names, p=probabilities))
        scenario = self._build(family, stage)
        self.sample_index += 1
        return scenario

    def sample_family(self, family: str, global_step: int) -> SampledTrainingScenario:
        """Sample a requested configured family, used to preserve audit quotas."""

        stage = self.stage_for_step(global_step)
        if family not in set(stage.get("families", ())):
            raise ValueError(f"family {family!r} is not enabled in stage {stage['name']}")
        scenario = self._build(family, stage)
        self.sample_index += 1
        return scenario

    def _trigger(self, stage: dict[str, Any]) -> int:
        low, high = stage["maneuver_trigger_steps"]
        return int(self.rng.integers(int(low), int(high) + 1))

    def _jitter(self, value: float, scale: float) -> float:
        return float(value + self.rng.uniform(-scale, scale))

    def _metadata(
        self,
        family: str,
        stage: dict[str, Any],
        targets: tuple[dict[str, Any], ...],
        encounter: str,
        maneuver_type: str = "NONE",
        direction: str = "NONE",
        dangerous: bool = False,
        trigger: int | None = None,
        magnitude: float = 0.0,
    ) -> ScenarioMetadata:
        own = np.asarray(self.config["ownship"]["start"], dtype=np.float64)
        target = targets[0]
        relative = np.asarray(target["position"], dtype=np.float64) - own
        own_heading = float(self.config["ownship"]["heading"])
        own_speed = float(self.config["ownship"]["speed"])
        own_velocity = own_speed * np.array([np.cos(own_heading), np.sin(own_heading)])
        target_velocity = float(target["speed"]) * np.array(
            [np.cos(float(target["heading"])), np.sin(float(target["heading"]))]
        )
        return ScenarioMetadata(
            scenario_id=f"train_{self.sample_index:07d}_{family}",
            scenario_family=family,
            encounter_type=encounter,
            target_count=len(targets),
            maneuver_type=maneuver_type,
            maneuver_direction=direction,
            maneuver_is_dangerous=bool(dangerous),
            maneuver_trigger_step=trigger,
            maneuver_trigger_time=(
                None
                if trigger is None
                else trigger
                * float(self.config["environment"]["integration_dt"])
                * int(self.config["environment"]["integration_substeps"])
            ),
            maneuver_magnitude=float(magnitude),
            initial_distance=float(np.linalg.norm(relative)),
            initial_relative_bearing=float(np.arctan2(relative[1], relative[0])),
            initial_relative_speed=float(np.linalg.norm(target_velocity - own_velocity)),
            scenario_difficulty=str(stage["name"]),
        )

    def _build(
        self, family: str, stage: dict[str, Any]
    ) -> SampledTrainingScenario:
        requested_family = family
        if family == "dangerous_single_mutation":
            family = str(self.rng.choice(("dangerous_turn", "dangerous_closing")))
        if requested_family in {"secondary_after_primary", "frequent_risk_ranking"}:
            seed_bounds = self.config["multitarget_scenarios"]["common"][
                "training_seed_range"
            ]
            scenario_seed = int(
                self.rng.integers(int(seed_bounds[0]), int(seed_bounds[1]) + 1)
            )
            realized = randomize_multitarget_scenario(
                requested_family,
                scenario_seed,
                self.config["multitarget_scenarios"],
            )
            trigger = realized.maneuver_step
            metadata = self._metadata(
                requested_family,
                stage,
                realized.targets,
                "MIXED_MULTI_TARGET_RISK",
                "THREAT_HANDOFF" if requested_family == "secondary_after_primary" else "RISK_RANKING_CHANGE",
                realized.pattern.upper(),
                True,
                trigger,
                float(realized.expected_risk_switch_count),
            )
            metadata = replace(
                metadata,
                scenario_seed=scenario_seed,
                mirror=realized.mirror,
                pattern=realized.pattern,
                maneuver_trigger_steps=realized.maneuver_steps,
                expected_risk_switch_count=realized.expected_risk_switch_count,
                risk_handoff_interval_steps=realized.risk_handoff_interval_steps,
            )
            realized_ownship = copy.deepcopy(self.config["ownship"])
            realized_ownship.update(copy.deepcopy(realized.ownship or {}))
            return SampledTrainingScenario(
                metadata=metadata,
                ownship=realized_ownship,
                targets=realized.targets,
                current=tuple(
                    float(value)
                    for value in (realized.environment_overrides or {}).get(
                        "current", (0.0, 0.0)
                    )
                ),
                static_obstacles=(),
                max_steps=realized.max_steps,
            )
        pi = float(np.pi)
        trigger = self._trigger(stage)
        duration = int(stage["maneuver_duration_steps"])
        position_jitter = float(stage["position_jitter"])
        targets: tuple[dict[str, Any], ...]
        encounter = "HEAD_ON_RISK"
        maneuver_type = "NONE"
        direction = "NONE"
        dangerous = False
        magnitude = 0.0
        current = (0.0, 0.0)
        obstacles: tuple[dict[str, Any], ...] = ()

        if family == "stable_single":
            kind = str(self.rng.choice(("head_on", "starboard_crossing", "overtaking")))
            if kind == "head_on":
                targets = (_target("primary", (self._jitter(29.0, position_jitter), 25.0), pi, 0.9),)
                encounter = "HEAD_ON_RISK"
            elif kind == "starboard_crossing":
                targets = (_target("primary", (19.0, self._jitter(9.0, position_jitter)), pi / 2, 1.2),)
                encounter = "STARBOARD_CROSSING_RISK"
            else:
                targets = (_target("primary", (16.0, 25.0), 0.0, 0.45),)
                encounter = "OVERTAKING_RISK"
        elif family == "dangerous_turn":
            yaw_fraction = float(self.rng.uniform(0.75, 1.0))
            targets = (
                _target(
                    "primary",
                    (self._jitter(24.0, position_jitter), self._jitter(12.0, position_jitter)),
                    pi / 2,
                    1.2,
                    "SINGLE_MANEUVER",
                    trigger_step=trigger,
                    duration_steps=duration,
                    yaw_rate_fraction=yaw_fraction,
                ),
            )
            encounter, maneuver_type, direction, dangerous = (
                "STARBOARD_CROSSING_RISK",
                "SINGLE_TURN",
                "TOWARD_OWNSHIP",
                True,
            )
            magnitude = yaw_fraction * float(self.config["target_vessels"]["max_yaw_rate"])
        elif family == "dangerous_closing":
            acceleration_fraction = float(self.rng.uniform(0.75, 1.0))
            targets = (
                _target(
                    "primary",
                    (self._jitter(31.0, position_jitter), 25.0),
                    pi,
                    0.35,
                    "SINGLE_MANEUVER",
                    trigger_step=trigger,
                    duration_steps=duration,
                    acceleration_fraction=acceleration_fraction,
                ),
            )
            maneuver_type, direction, dangerous = (
                "SINGLE_ACCELERATION",
                "INCREASE_CLOSING",
                True,
            )
            magnitude = acceleration_fraction * float(
                self.config["target_vessels"]["max_acceleration"]
            )
        elif family == "safe_change":
            kind = str(self.rng.choice(("turn_away", "decelerate", "stop")))
            if kind == "turn_away":
                yaw_fraction = float(self.rng.uniform(0.75, 1.0))
                targets = (
                    _target(
                        "primary",
                        (self._jitter(29.0, position_jitter), 25.0),
                        pi,
                        0.9,
                        "SINGLE_MANEUVER",
                        trigger_step=trigger,
                        duration_steps=duration,
                        yaw_rate_fraction=yaw_fraction,
                    ),
                )
                maneuver_type, direction = "SINGLE_TURN", "AWAY_FROM_OWNSHIP"
                magnitude = yaw_fraction * float(
                    self.config["target_vessels"]["max_yaw_rate"]
                )
            else:
                acceleration_fraction = -float(self.rng.uniform(0.8, 1.0))
                stop_duration = duration if kind == "decelerate" else max(duration, 6)
                targets = (
                    _target(
                        "primary",
                        (self._jitter(19.0, position_jitter), self._jitter(7.0, position_jitter)),
                        pi / 2,
                        1.5,
                        "SINGLE_MANEUVER",
                        trigger_step=trigger,
                        duration_steps=stop_duration,
                        acceleration_fraction=acceleration_fraction,
                    ),
                )
                maneuver_type = "SINGLE_STOP" if kind == "stop" else "SINGLE_DECELERATION"
                direction = "REDUCE_CLOSING"
                encounter = "STARBOARD_CROSSING_RISK"
                magnitude = abs(acceleration_fraction) * float(
                    self.config["target_vessels"]["max_acceleration"]
                )
        elif family == "multi_target_mutation":
            yaw_fraction = float(self.rng.uniform(0.75, 1.0))
            targets = (
                _target(
                    "mutating",
                    (self._jitter(24.0, position_jitter), self._jitter(12.0, position_jitter)),
                    pi / 2,
                    1.2,
                    "SINGLE_MANEUVER",
                    trigger_step=trigger,
                    duration_steps=duration,
                    yaw_rate_fraction=yaw_fraction,
                ),
                _target("stable_left", (25.0, 39.0), -pi / 2, 0.85),
                _target("stable_ahead", (32.0, 27.5), pi, 0.7),
            )
            encounter, maneuver_type, direction, dangerous = (
                "STARBOARD_CROSSING_RISK",
                "SINGLE_TURN",
                "TOWARD_OWNSHIP",
                True,
            )
            magnitude = yaw_fraction * float(self.config["target_vessels"]["max_yaw_rate"])
        elif family == "disturbance":
            current_scale = float(stage.get("current_scale", 0.12))
            current = (
                float(self.rng.uniform(-current_scale, current_scale)),
                float(self.rng.uniform(-current_scale, current_scale)),
            )
            targets = (
                _target("primary", (19.0, 9.0), pi / 2, 1.15),
                _target("secondary", (30.0, 32.0), -pi / 2, 0.65),
            )
            obstacles = ({"position": [24.0, 19.0], "radius": 1.5},)
            encounter = "STARBOARD_CROSSING_RISK"
        else:
            raise ValueError(f"unknown training scenario family {family!r}")

        metadata = self._metadata(
            requested_family,
            stage,
            targets,
            encounter,
            maneuver_type,
            direction,
            dangerous,
            trigger if maneuver_type != "NONE" else None,
            magnitude,
        )
        return SampledTrainingScenario(
            metadata=metadata,
            ownship=copy.deepcopy(self.config["ownship"]),
            targets=targets,
            current=current,
            static_obstacles=obstacles,
            max_steps=int(stage["max_episode_steps"]),
        )


def apply_training_scenario(
    environment_config: dict[str, Any], scenario: SampledTrainingScenario
) -> dict[str, Any]:
    """Apply a sampled primitive without exposing validation to the policy."""

    resolved = copy.deepcopy(environment_config)
    resolved["ownship"] = copy.deepcopy(scenario.ownship)
    resolved["target_vessels"]["vessels"] = [copy.deepcopy(item) for item in scenario.targets]
    resolved["environment"]["current"] = list(scenario.current)
    resolved["environment"]["static_obstacles"] = [
        copy.deepcopy(item) for item in scenario.static_obstacles
    ]
    resolved["environment"]["max_episode_steps"] = int(scenario.max_steps)
    resolved["environment"]["spawn_jitter"] = 0.0
    return resolved


def scenario_to_dict(scenario: SampledTrainingScenario) -> dict[str, Any]:
    """Serialize one sampled primitive for a reusable validated manifest."""

    return asdict(scenario)


def scenario_from_dict(data: dict[str, Any]) -> SampledTrainingScenario:
    """Restore one manifest scenario with immutable tuple fields."""

    metadata = dict(data["metadata"])
    metadata["maneuver_trigger_steps"] = tuple(metadata.get("maneuver_trigger_steps", ()))
    return SampledTrainingScenario(
        metadata=ScenarioMetadata(**metadata),
        ownship=copy.deepcopy(data["ownship"]),
        targets=tuple(copy.deepcopy(data["targets"])),
        current=tuple(float(value) for value in data["current"]),
        static_obstacles=tuple(copy.deepcopy(data["static_obstacles"])),
        max_steps=int(data["max_steps"]),
    )


def _without_maneuvers(scenario: SampledTrainingScenario) -> SampledTrainingScenario:
    targets = []
    for target in scenario.targets:
        item = copy.deepcopy(target)
        if item["behavior"] == "SINGLE_MANEUVER":
            item["behavior"] = "CV"
            item["behavior_parameters"] = {}
        targets.append(item)
    return replace(scenario, targets=tuple(targets))


def _rollout(
    environment_config: dict[str, Any],
    scenario: SampledTrainingScenario,
    action_index: int,
    seed: int,
) -> ReferenceRollout:
    env = TMIEnv(apply_training_scenario(environment_config, scenario), seed=seed)
    return _rollout_with_env(
        env, scenario, lambda environment, observation, step: action_index, seed
    )


def _rollout_with_env(
    env: TMIEnv,
    scenario: SampledTrainingScenario,
    policy,
    seed: int,
) -> ReferenceRollout:
    """Reset and reuse one already validated environment across counterfactuals."""

    observation, _ = env.reset(seed=seed)
    minimum = min((target.distance for target in observation.targets), default=float("inf"))
    intrusion = False
    result = None
    steps = 0
    collision_step = None
    for _ in range(scenario.max_steps):
        result = env.step(int(policy(env, observation, steps)))
        observation = result.observation
        steps += 1
        minimum = min(
            minimum,
            min((target.distance for target in observation.targets), default=float("inf")),
        )
        intrusion = intrusion or result.info.safety.ship_domain_intrusion > 0.0
        if result.terminated or result.truncated:
            if result.info.termination_reason == "collision":
                collision_step = steps - 1
            break
    reason = "normal" if result is None else result.info.termination_reason
    return ReferenceRollout(
        collision=reason == "collision",
        reached_goal=reason == "goal",
        timeout=reason == "time_limit",
        safety_domain_intrusion=intrusion,
        minimum_distance=float(minimum),
        steps=steps,
        collision_step=collision_step,
    )


def _rollout_policy(
    environment_config: dict[str, Any],
    scenario: SampledTrainingScenario,
    policy,
    seed: int,
) -> ReferenceRollout:
    env = TMIEnv(apply_training_scenario(environment_config, scenario), seed=seed)
    return _rollout_with_env(env, scenario, policy, seed)


def _direct_to_goal_policy(env: TMIEnv, observation, step: int) -> int:
    del step
    lateral = float(observation.goal_relative[1])
    forward = max(float(observation.goal_relative[0]), 1e-6)
    bearing = float(np.arctan2(lateral, forward))
    if bearing > 0.20:
        return 10
    if bearing > 0.05:
        return 11
    if bearing < -0.20:
        return 14
    if bearing < -0.05:
        return 13
    return 12


def _rollout_sequence(
    environment_config: dict[str, Any],
    scenario: SampledTrainingScenario,
    actions: tuple[int, ...],
    hold_steps: int,
    seed: int,
) -> ReferenceRollout:
    return _rollout_policy(
        environment_config,
        scenario,
        lambda env, observation, step: actions[
            min(step // max(hold_steps, 1), len(actions) - 1)
        ],
        seed,
    )


def _rollout_delayed_action(
    environment_config: dict[str, Any],
    scenario: SampledTrainingScenario,
    neutral_action: int,
    avoidance_action: int,
    change_step: int,
    seed: int,
) -> ReferenceRollout:
    return _rollout_policy(
        environment_config,
        scenario,
        lambda env, observation, step: (
            neutral_action if step < change_step else avoidance_action
        ),
        seed,
    )


def _invalid_geometry(
    environment_config: dict[str, Any], scenario: SampledTrainingScenario
) -> bool:
    width = float(environment_config["environment"]["width"])
    height = float(environment_config["environment"]["height"])
    own = np.asarray(scenario.ownship["start"], dtype=np.float64)
    safe = float(environment_config["ship_domain"]["phase1_radius"])
    if not (0.0 < own[0] < width and 0.0 < own[1] < height):
        return True
    for target in scenario.targets:
        position = np.asarray(target["position"], dtype=np.float64)
        if not (0.0 < position[0] < width and 0.0 < position[1] < height):
            return True
        if float(np.linalg.norm(position - own)) <= safe:
            return True
    trigger = scenario.metadata.maneuver_trigger_step
    if trigger is not None and trigger >= scenario.max_steps:
        return True
    return False


def _estimate_last_safe_response(
    env: TMIEnv,
    scenario: SampledTrainingScenario,
    neutral_action: int,
    candidates: tuple[int, ...],
    trigger: int,
    collision_step: int | None,
    solvable_distance: float,
    seed: int,
) -> int | None:
    upper = min(
        scenario.max_steps - 1,
        collision_step if collision_step is not None else trigger + 20,
    )

    def safe_at(step: int) -> bool:
        for action in candidates:
            result = _rollout_with_env(
                env,
                scenario,
                lambda environment, observation, rollout_step, selected=action: (
                    neutral_action if rollout_step < step else selected
                ),
                seed,
            )
            if not result.collision and result.minimum_distance >= solvable_distance:
                return True
        return False

    if upper < trigger or not safe_at(trigger):
        return None
    low = trigger
    high = upper
    while low < high:
        midpoint = (low + high + 1) // 2
        if safe_at(midpoint):
            low = midpoint
        else:
            high = midpoint - 1
    return low


def validate_training_scenario(
    environment_config: dict[str, Any],
    scenario: SampledTrainingScenario,
    config: dict[str, Any],
    seed: int,
) -> tuple[SampledTrainingScenario, ScenarioValidation]:
    """Validate conflict and solvability with simulator-only reference rollouts."""

    horizon = min(
        scenario.max_steps,
        int(config["scenario_validation"]["validation_horizon_steps"]),
    )
    validation_scenario = replace(scenario, max_steps=horizon)
    prototype = TMIEnv(
        apply_training_scenario(environment_config, validation_scenario), seed=seed
    )
    reference_action = int(config["scenario_validation"]["reference_action"])
    neutral = _rollout_with_env(
        prototype,
        validation_scenario,
        lambda environment, observation, step: reference_action,
        seed,
    )
    direct_to_goal = _rollout_with_env(
        prototype, validation_scenario, _direct_to_goal_policy, seed
    )
    counterfactual = None
    conflict_source = neutral
    if scenario.metadata.scenario_family == "safe_change":
        counterfactual_scenario = _without_maneuvers(validation_scenario)
        counterfactual_env = TMIEnv(
            apply_training_scenario(environment_config, counterfactual_scenario),
            seed=seed,
        )
        counterfactual = _rollout_with_env(
            counterfactual_env,
            counterfactual_scenario,
            lambda environment, observation, step: reference_action,
            seed,
        )
        conflict_source = counterfactual
    conflict_distance = float(config["scenario_validation"]["conflict_distance"])
    potential_conflict = bool(
        conflict_source.collision
        or conflict_source.safety_domain_intrusion
        or conflict_source.minimum_distance <= conflict_distance
        or direct_to_goal.collision
        or direct_to_goal.safety_domain_intrusion
        or direct_to_goal.minimum_distance <= conflict_distance
    )
    candidates = tuple(int(item) for item in config["scenario_validation"]["candidate_actions"])
    rollouts = [
        _rollout_with_env(
            prototype,
            validation_scenario,
            lambda environment, observation, step, fixed=action: fixed,
            seed,
        )
        for action in candidates
    ]
    fixed_ranked = sorted(
        zip(candidates, rollouts),
        key=lambda item: (
            not item[1].collision,
            item[1].minimum_distance,
            item[1].reached_goal,
        ),
        reverse=True,
    )
    solvable_distance = float(config["scenario_validation"]["solvable_distance"])
    best = fixed_ranked[0][1]
    fixed_action_solvable = bool(
        not best.collision and best.minimum_distance >= solvable_distance
    )
    sequence_depth = int(config["scenario_validation"].get("sequence_depth", 1))
    if sequence_depth >= 2 and not fixed_action_solvable:
        shortlist = tuple(item[0] for item in fixed_ranked[:4])
        hold_steps = int(config["scenario_validation"].get("sequence_hold_steps", 4))
        rollouts.extend(
            _rollout_with_env(
                prototype,
                validation_scenario,
                lambda environment, observation, step, actions=(first, second): actions[
                    min(step // max(hold_steps, 1), len(actions) - 1)
                ],
                seed,
            )
            for first in shortlist
            for second in shortlist
            if first != second
        )
        best = max(
            rollouts,
            key=lambda item: (
                not item.collision,
                item.minimum_distance,
                item.reached_goal,
            ),
        )
    solvable = bool(not best.collision and best.minimum_distance >= solvable_distance)
    safe_change_improved = True
    if scenario.metadata.scenario_family == "safe_change":
        assert counterfactual is not None
        safe_change_improved = bool(
            not neutral.collision
            and neutral.minimum_distance
            >= counterfactual.minimum_distance
            + float(config["scenario_validation"]["safe_improvement_margin"])
        )
        solvable = solvable and safe_change_improved
    trigger = scenario.metadata.maneuver_trigger_step
    maneuver_triggered = trigger is None or trigger < neutral.steps
    invalid_geometry = _invalid_geometry(environment_config, validation_scenario)
    clearly_unsolvable = bool(potential_conflict and not solvable and not invalid_geometry)
    last_safe = None
    available_steps = None
    available_time = None
    if trigger is not None and potential_conflict and not invalid_geometry:
        last_safe = _estimate_last_safe_response(
            prototype,
            validation_scenario,
            reference_action,
            tuple(item[0] for item in fixed_ranked),
            trigger,
            neutral.collision_step,
            solvable_distance,
            seed,
        )
        if last_safe is not None:
            available_steps = max(last_safe - trigger + 1, 0)
            available_time = available_steps * float(environment_config["environment"]["integration_dt"]) * int(
                environment_config["environment"]["integration_substeps"]
            )
            minimum_response = int(
                config["scenario_validation"].get("minimum_response_steps", 1)
            )
            solvable = solvable and available_steps >= minimum_response
    validated = replace(
        scenario,
        metadata=replace(
            scenario.metadata,
            potential_conflict_validated=potential_conflict,
            scenario_solvable=solvable,
            estimated_last_safe_response_step=last_safe,
            available_response_steps=available_steps,
            available_response_time=available_time,
            invalid_geometry=invalid_geometry,
            clearly_unsolvable=clearly_unsolvable,
        ),
    )
    return validated, ScenarioValidation(
        potential_conflict=potential_conflict,
        solvable=solvable,
        maneuver_triggered=maneuver_triggered,
        safe_change_improved=safe_change_improved,
        pretrend_steps=0 if trigger is None else trigger,
        neutral=neutral,
        counterfactual=counterfactual,
        best_avoidance=best,
        direct_to_goal=direct_to_goal,
        invalid_geometry=invalid_geometry,
        clearly_unsolvable=clearly_unsolvable,
        estimated_last_safe_response_step=last_safe,
        available_response_steps=available_steps,
        available_response_time=available_time,
    )
