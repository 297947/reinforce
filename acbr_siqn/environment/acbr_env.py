"""Single-ownship environment with optional maneuver beliefs and prediction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from acbr_siqn.environment.action_space import (
    CommandConstraintController,
    DiscreteManeuverSpace,
)
from acbr_siqn.environment.contracts import (
    ActionDecision,
    NavigationRewardBreakdown,
    SafetyCostBreakdown,
    SceneObservation,
    StepDiagnostics,
    StepResult,
)
from acbr_siqn.environment.observation_builder import (
    ObservationBuilder,
    closest_point_of_approach,
)
from acbr_siqn.environment.scenario_generator import ScenarioGenerator
from acbr_siqn.environment.target_behaviors import BehaviorContext
from acbr_siqn.risk.ship_domain import AsymmetricShipDomain
from acbr_siqn.utils.config import load_config, validate_config
from acbr_siqn.utils.seeding import seed_everything
from acbr_siqn.utils.validation import require_finite


class ACBREnv:
    """Configuration-driven environment with explicit signal separation."""

    def __init__(self, config: dict[str, Any], seed: int | None = None):
        validate_config(config)
        if config.get("mode") not in {
            "acbr_phase1",
            "acbr_phase2",
            "acbr_phase3",
            "acbr_phase4",
            "acbr_phase5",
            "acbr_phase6",
            "acbr_phase7",
        }:
            raise ValueError("ACBREnv requires an ACBR phase configuration")
        self.config = config
        self.seed = int(config["training"]["seed"] if seed is None else seed)
        self.rng = seed_everything(self.seed)
        self.action_space = DiscreteManeuverSpace(config["action_space"])
        self.command_controller = CommandConstraintController(
            self.action_space, config["action_space"]
        )
        self.scenario_generator = ScenarioGenerator(config, self.seed)
        self.observation_builder = ObservationBuilder(
            config["observation"], config["short_term_risk"]
        )
        domain = config["ship_domain"]
        self.actual_ship_domain = AsymmetricShipDomain(
            fore=float(domain["fore"]),
            aft=float(domain["aft"]),
            port=float(domain["port"]),
            starboard=float(domain["starboard"]),
        )
        environment = config["environment"]
        self.dt = float(environment["integration_dt"])
        self.substeps = int(environment["integration_substeps"])
        self.max_episode_steps = int(environment["max_episode_steps"])
        self.width = float(environment["width"])
        self.height = float(environment["height"])
        self.belief_tracker = None
        if config["belief"].get("enabled"):
            from acbr_siqn.belief.open_set_filter import MultiTargetBeliefTracker

            target_config = config["target_vessels"]
            self.belief_tracker = MultiTargetBeliefTracker(
                config["belief"],
                decision_dt=self.dt * self.substeps,
                nominal_acceleration=float(target_config["max_acceleration"]),
                nominal_turn_rate=float(target_config["max_yaw_rate"]),
            )
        self.episode_step = 0
        self._done = False
        self.reset(seed=self.seed)

    @classmethod
    def from_config_file(cls, path: str | Path, seed: int | None = None) -> "ACBREnv":
        """Load a validated JSON config and construct the environment."""

        return cls(load_config(path), seed=seed)

    @property
    def learned_ownship_count(self) -> int:
        """The controlled-agent invariant, exposed for integration checks."""

        return int(self.ownship.learned_controlled)

    @property
    def action_size(self) -> int:
        """Number of ownship actions."""

        return self.action_space.n

    def reset(self, seed: int | None = None) -> tuple[SceneObservation, dict[str, Any]]:
        """Reset scenario, target policies, action constraints, and histories."""

        if seed is not None:
            self.seed = int(seed)
            self.rng = seed_everything(self.seed)
            self.scenario_generator.reseed(self.seed)
        scenario = self.scenario_generator.generate()
        self.ownship = scenario.ownship
        self.targets = scenario.targets
        self.obstacles = scenario.obstacles
        self.current = scenario.current
        self.command_controller.reset()
        if self.belief_tracker is not None:
            self.belief_tracker.reset()
        self.episode_step = 0
        self._done = False
        observation = self._observation()
        return observation, {
            "seed": self.seed,
            "learned_ownship_count": self.learned_ownship_count,
            "target_count": len(self.targets),
        }

    def _observation(self) -> SceneObservation:
        observation = self.observation_builder.build(
            self.ownship, self.targets, self.obstacles, self.current
        )
        if self.belief_tracker is not None:
            beliefs = self.belief_tracker.update_histories(
                observation.target_history, self.episode_step
            )
            observation = replace(observation, belief_summaries=beliefs)
        require_finite("ownship observation", observation.ownship)
        require_finite("goal-relative observation", observation.goal_relative)
        for target in observation.targets:
            require_finite(f"target {target.target_id} observation", (
                *target.relative_position,
                *target.relative_velocity,
                target.distance,
                target.bearing,
                target.heading_difference,
                target.speed,
            ))
        return observation

    def _automatic_emergency(self) -> bool:
        emergency_distance = float(self.config["action_space"]["emergency_distance"])
        return any(
            np.linalg.norm(target.position - self.ownship.position)
            <= emergency_distance
            for target in self.targets
        )

    def _target_contexts(
        self, speed_command: float = 0.0, yaw_rate_command: float = 0.0
    ) -> list[BehaviorContext]:
        own_velocity = self.ownship.ground_velocity(self.current)
        contexts: list[BehaviorContext] = []
        for target in self.targets:
            target_velocity = target.ground_velocity(self.current)
            contexts.append(
                BehaviorContext(
                    step_index=self.episode_step,
                    target_position=(float(target.x), float(target.y)),
                    target_velocity=(float(target_velocity[0]), float(target_velocity[1])),
                    target_heading=float(target.heading),
                    target_speed=float(target.speed),
                    ownship_position=(float(self.ownship.x), float(self.ownship.y)),
                    ownship_velocity=(float(own_velocity[0]), float(own_velocity[1])),
                    ownship_heading=float(self.ownship.heading),
                    ownship_speed_command=float(speed_command),
                    ownship_yaw_rate_command=float(yaw_rate_command),
                )
            )
        return contexts

    def _collision_indicator(self) -> float:
        for target in self.targets:
            if np.linalg.norm(target.position - self.ownship.position) <= (
                target.collision_radius + self.ownship.collision_radius
            ):
                return 1.0
        for obstacle in self.obstacles:
            distance = np.linalg.norm(
                np.array([obstacle.x, obstacle.y]) - self.ownship.position
            )
            if distance <= obstacle.radius + self.ownship.collision_radius:
                return 1.0
        return 0.0

    def _safety_breakdown(self) -> SafetyCostBreakdown:
        collision_indicator = self._collision_indicator()
        horizon = float(self.config["short_term_risk"]["cpa_horizon_seconds"])
        dangerous_dcpa = float(self.config["short_term_risk"]["dangerous_dcpa"])
        own_velocity = self.ownship.ground_velocity(self.current)
        minimum_domain_distance = np.inf
        cpa_severity = 0.0
        for target in self.targets:
            relative_position = target.position - self.ownship.position
            minimum_domain_distance = min(
                minimum_domain_distance,
                self.actual_ship_domain.normalized_distance(
                    self.ownship.position,
                    target.position,
                    target.heading,
                ),
            )
            relative_velocity = target.ground_velocity(self.current) - own_velocity
            dcpa, tcpa = closest_point_of_approach(
                relative_position, relative_velocity, horizon
            )
            if 0.0 < tcpa < horizon:
                cpa_severity = max(
                    cpa_severity,
                    max(1.0 - dcpa / dangerous_dcpa, 0.0) ** 2,
                )

        domain_severity = (
            max(1.0 - minimum_domain_distance, 0.0) ** 2
            if np.isfinite(minimum_domain_distance)
            else 0.0
        )

        weights = self.config["safety_cost"]
        breakdown = SafetyCostBreakdown(
            collision=float(weights["collision"]) * collision_indicator,
            ship_domain_intrusion=float(weights["ship_domain_intrusion"])
            * domain_severity,
            dangerous_cpa=float(weights["dangerous_cpa"]) * cpa_severity,
        )
        require_finite("actual safety cost", (breakdown.collision, breakdown.ship_domain_intrusion, breakdown.dangerous_cpa))
        return breakdown

    def _navigation_breakdown(
        self,
        distance_before: float,
        decision: ActionDecision,
        reached_goal: bool,
    ) -> NavigationRewardBreakdown:
        reward = self.config["reward"]
        max_longitudinal = max(
            abs(value)
            for value in self.config["action_space"]["longitudinal_commands"].values()
        )
        max_yaw = max(
            abs(value)
            for value in self.config["action_space"]["yaw_rate_commands"].values()
        )
        energy = (
            abs(decision.applied_longitudinal_command) / max(max_longitudinal, 1e-12)
            + abs(decision.applied_yaw_rate_command) / max(max_yaw, 1e-12)
        )
        longitudinal_change = (
            decision.applied_longitudinal_command
            - decision.previous_longitudinal_command
        ) / max(max_longitudinal, 1e-12)
        yaw_change = (
            decision.applied_yaw_rate_command
            - decision.previous_yaw_rate_command
        ) / max(max_yaw, 1e-12)
        smoothness = longitudinal_change**2 + yaw_change**2
        breakdown = NavigationRewardBreakdown(
            goal_progress=float(reward["goal_progress_scale"])
            * (distance_before - self.ownship.distance_to_goal()),
            goal_completion=float(reward["goal_completion"]) if reached_goal else 0.0,
            time_cost=float(reward["time_cost"]),
            energy_cost=-float(reward["energy_cost_scale"]) * energy,
            action_smoothness=-float(reward["action_smoothness_scale"])
            * smoothness,
        )
        require_finite("navigation reward", (
            breakdown.goal_progress,
            breakdown.goal_completion,
            breakdown.time_cost,
            breakdown.energy_cost,
            breakdown.action_smoothness,
        ))
        return breakdown

    def _colregs_violation_score(
        self, observation: SceneObservation, decision: ActionDecision
    ) -> float:
        yaw = decision.applied_yaw_rate_command
        maximum_yaw = max(
            abs(value)
            for value in self.config["action_space"]["yaw_rate_commands"].values()
        )
        epsilon = 1e-9
        scores: list[float] = []
        for encounter in observation.encounters:
            if encounter.encounter in {"HEAD_ON_RISK", "STARBOARD_CROSSING_RISK"}:
                if yaw < -epsilon:
                    scores.append(0.0)
                elif yaw > epsilon:
                    scores.append(1.0)
                else:
                    scores.append(0.5)
            elif encounter.encounter in {"PORT_CROSSING_RISK", "OVERTAKING_RISK"}:
                scores.append(min(1.0, abs(yaw) / max(maximum_yaw, epsilon)))
        return max(scores, default=0.0)

    def step(self, action_index: int, emergency_redecision: bool = False) -> StepResult:
        """Advance one decision with one learned action and independent targets."""

        if self._done:
            raise RuntimeError("step() called after termination; reset the environment")
        emergency = bool(emergency_redecision or self._automatic_emergency())
        decision = self.command_controller.decide(action_index, emergency=emergency)
        distance_before = self.ownship.distance_to_goal()
        contexts = self._target_contexts(
            decision.applied_longitudinal_command,
            decision.applied_yaw_rate_command,
        )

        self.ownship.integrate(
            decision.applied_longitudinal_command,
            decision.applied_yaw_rate_command,
            self.current,
            self.dt,
            self.substeps,
        )
        for target, context in zip(self.targets, contexts):
            target.step(context, self.current, self.dt, self.substeps)
        self.episode_step += 1

        safety = self._safety_breakdown()
        reached_goal = self.ownship.reached_goal()
        navigation = self._navigation_breakdown(distance_before, decision, reached_goal)
        collision = safety.collision > 0.0
        terminated = bool(collision or reached_goal)
        truncated = bool(self.episode_step >= self.max_episode_steps and not terminated)
        observation = self._observation()
        colregs_score = self._colregs_violation_score(observation, decision)

        if collision:
            termination_reason = "collision"
        elif reached_goal:
            termination_reason = "goal"
        elif truncated:
            termination_reason = "time_limit"
        else:
            termination_reason = "normal"
        self._done = terminated or truncated
        diagnostics = StepDiagnostics(
            navigation=navigation,
            safety=safety,
            colregs_violation_score=colregs_score,
            action=decision,
            termination_reason=termination_reason,
            target_behaviors=tuple(
                (target.target_id, target.behavior.kind.value) for target in self.targets
            ),
        )
        require_finite(
            "step signals",
            (navigation.total, safety.total, colregs_score),
        )
        return StepResult(
            observation=observation,
            navigation_reward=navigation.total,
            actual_safety_cost=safety.total,
            terminated=terminated,
            truncated=truncated,
            info=diagnostics,
        )
