"""Empirical `G_H(s,a)` with base or action-conditioned target transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
)
from acbr_siqn.colregs.candidate_compliance import (
    CandidateComplianceEstimate,
    CandidateComplianceEvaluator,
)
from acbr_siqn.colregs.phase_machine import EncounterPhase
from acbr_siqn.colregs.responsibility import OwnshipResponsibility
from acbr_siqn.environment.contracts import SceneObservation
from acbr_siqn.risk.candidate_features import CandidateEncounterFeatureBuilder
from acbr_siqn.risk.candidate_rollout import (
    CandidateOwnshipRollout,
    OwnshipTrajectory,
)
from acbr_siqn.risk.cvar import upper_tail_cost_cvar
from acbr_siqn.risk.ship_domain import AsymmetricShipDomain
from acbr_siqn.risk.target_sampler import (
    CommonRandomNumbers,
    TargetTrajectorySampler,
    TargetTrajectorySamples,
)


@dataclass(frozen=True)
class RiskGeometryDiagnostics:
    """Optional copies of geometry already used by the formal risk path."""

    ownship_positions: np.ndarray
    target_mean_positions: Mapping[str, np.ndarray]
    target_sample_positions: Mapping[str, np.ndarray] | None = None


@dataclass(frozen=True)
class ShortTermRiskEstimate:
    """One action's empirical short-horizon cost distribution and summaries."""

    action_index: int
    cost_samples: np.ndarray
    upper_tail_cvar: float
    predicted_collision_probability: float
    candidate_compliance: tuple[CandidateComplianceEstimate, ...] = ()
    diagnostics: RiskGeometryDiagnostics | None = None

    def __post_init__(self) -> None:
        samples = np.asarray(self.cost_samples, dtype=np.float64)
        if self.action_index < 0:
            raise ValueError("risk action_index must be non-negative")
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("risk cost_samples must be a non-empty vector")
        if not np.isfinite(samples).all() or np.any(samples < 0.0):
            raise ValueError("risk cost_samples must be finite and non-negative")
        if not np.isfinite(self.upper_tail_cvar) or self.upper_tail_cvar < 0.0:
            raise ValueError("upper_tail_cvar must be finite and non-negative")
        if not 0.0 <= self.predicted_collision_probability <= 1.0:
            raise ValueError(
                "predicted_collision_probability must lie in [0, 1]"
            )


class ShortTermRiskEvaluator:
    """Evaluate all candidates with target samples shared across actions."""

    def __init__(
        self,
        config: dict[str, Any],
        action_conditioned_model: ActionConditionedTransitionResidual | None = None,
    ):
        risk = config["short_term_risk"]
        domain = config["ship_domain"]
        self.sample_count = int(config["prediction"]["trajectory_samples"])
        self.horizon_steps = int(config["prediction"]["horizon_steps"])
        self.beta = float(risk["upper_tail_beta"])
        self.collision_cost = float(risk["collision_cost"])
        self.domain_intrusion_cost = float(risk["domain_intrusion_cost"])
        self.static_obstacle_cost_weight = float(
            risk["static_obstacle_cost"]
        )
        self.static_safety_distance = float(risk["static_safety_distance"])
        self.discount_factor = float(risk["discount_factor"])
        self.multi_vessel_aggregation = str(risk["multi_vessel_aggregation"])
        self.logsumexp_eta = float(risk.get("logsumexp_eta", 1.0))
        self.ownship_radius = float(config["ownship"]["collision_radius"])
        self.domain = AsymmetricShipDomain(
            fore=float(domain["fore"]),
            aft=float(domain["aft"]),
            port=float(domain["port"]),
            starboard=float(domain["starboard"]),
        )
        self.ownship_rollout = CandidateOwnshipRollout(config)
        self.target_sampler = TargetTrajectorySampler(
            config, action_conditioned_model=action_conditioned_model
        )
        self.action_conditioned_transition = (
            self.target_sampler.mode_predictor.action_conditioned
        )
        self.candidate_feature_builder = (
            CandidateEncounterFeatureBuilder(config)
            if self.action_conditioned_transition
            else None
        )
        required_compliance_keys = {
            "risk_dcpa",
            "compliance_yaw_threshold",
            "candidate_compliance_speed_threshold",
            "candidate_compliance_distance_margin",
            "candidate_compliance_timely_fraction",
        }
        self.candidate_compliance_evaluator = (
            CandidateComplianceEvaluator(config["colregs"])
            if required_compliance_keys.issubset(config["colregs"])
            else None
        )
        self.default_seed = int(config["training"]["seed"])

    @staticmethod
    def _body_obstacles_to_world(
        observation: SceneObservation,
    ) -> tuple[tuple[np.ndarray, float], ...]:
        ownship_position = np.asarray(observation.ownship[:2], dtype=np.float64)
        heading = float(observation.ownship[2])
        cosine = np.cos(heading)
        sine = np.sin(heading)
        body_to_world = np.array(
            [[cosine, -sine], [sine, cosine]], dtype=np.float64
        )
        return tuple(
            (
                ownship_position
                + body_to_world @ np.asarray(obstacle[:2], dtype=np.float64),
                float(obstacle[2]),
            )
            for obstacle in observation.static_obstacles
        )

    def _target_costs(
        self,
        ownship: OwnshipTrajectory,
        target: TargetTrajectorySamples,
    ) -> tuple[np.ndarray, np.ndarray]:
        own_positions = ownship.positions[None, :, :]
        relative_world = own_positions - target.positions
        cosine = np.cos(target.headings)
        sine = np.sin(target.headings)
        longitudinal = cosine * relative_world[:, :, 0] + sine * relative_world[:, :, 1]
        port_positive = (
            -sine * relative_world[:, :, 0]
            + cosine * relative_world[:, :, 1]
        )
        starboard_positive = -port_positive
        longitudinal_radius = np.where(
            longitudinal >= 0.0, self.domain.fore, self.domain.aft
        )
        lateral_radius = np.where(
            starboard_positive >= 0.0,
            self.domain.starboard,
            self.domain.port,
        )
        normalized = np.sqrt(
            (longitudinal / longitudinal_radius) ** 2
            + (starboard_positive / lateral_radius) ** 2
        )
        intrusion = np.clip(1.0 - normalized, 0.0, 1.0)
        separation = np.linalg.norm(relative_world, axis=2)
        collision = separation <= (self.ownship_radius + target.collision_radius)
        cost = (
            self.domain_intrusion_cost * intrusion**2
            + self.collision_cost * collision.astype(np.float64)
        )
        return cost, collision

    def _aggregate_target_costs(self, costs: np.ndarray) -> np.ndarray:
        """Aggregate the target dimension using F13 or an explicit ablation."""

        values = np.asarray(costs, dtype=np.float64)
        if values.ndim < 1 or values.shape[0] == 0:
            raise ValueError("target costs require a non-empty target dimension")
        if not np.isfinite(values).all():
            raise ValueError("target costs must be finite")
        if self.multi_vessel_aggregation == "logsumexp":
            scaled = self.logsumexp_eta * values
            maximum = np.max(scaled, axis=0)
            return (
                maximum
                + np.log(np.sum(np.exp(scaled - maximum), axis=0))
            ) / self.logsumexp_eta
        if self.multi_vessel_aggregation == "maximum":
            return np.max(values, axis=0)
        if self.multi_vessel_aggregation == "sum":
            return np.sum(values, axis=0)
        raise ValueError("unsupported multi-vessel aggregation")

    def _static_costs(
        self,
        ownship: OwnshipTrajectory,
        obstacles: tuple[tuple[np.ndarray, float], ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        cost = np.zeros(self.horizon_steps, dtype=np.float64)
        collision = np.zeros(self.horizon_steps, dtype=bool)
        for obstacle_position, obstacle_radius in obstacles:
            separation = np.linalg.norm(
                ownship.positions - obstacle_position[None, :], axis=1
            )
            minimum_clearance = np.maximum(
                separation - self.ownship_radius - obstacle_radius, 0.0
            )
            outside = separation >= (
                self.ownship_radius
                + obstacle_radius
                + self.static_safety_distance
            )
            severity = np.clip(
                1.0 - minimum_clearance / self.static_safety_distance,
                0.0,
                1.0,
            )
            severity = np.where(outside, 0.0, severity)
            obstacle_collision = separation <= (
                self.ownship_radius + obstacle_radius
            )
            obstacle_cost = (
                self.static_obstacle_cost_weight * severity**2
            )
            cost = np.maximum(cost, obstacle_cost)
            collision |= obstacle_collision
        return cost, collision

    def _evaluate_one(
        self,
        ownship: OwnshipTrajectory,
        target_samples: dict[str, TargetTrajectorySamples],
        obstacles: tuple[tuple[np.ndarray, float], ...],
        compliance_contexts: Mapping[
            str, tuple[OwnshipResponsibility, EncounterPhase]
        ]
        | None = None,
        diagnostics_level: int = 0,
    ) -> ShortTermRiskEstimate:
        target_costs: list[np.ndarray] = []
        collision = np.zeros(
            (self.sample_count, self.horizon_steps), dtype=bool
        )
        for target in target_samples.values():
            cost, target_collision = self._target_costs(ownship, target)
            target_costs.append(cost)
            collision |= target_collision
        if target_costs:
            stacked = np.stack(target_costs, axis=0)
            dynamic_cost = self._aggregate_target_costs(stacked)
        else:
            dynamic_cost = np.zeros(
                (self.sample_count, self.horizon_steps), dtype=np.float64
            )
        static_cost, static_collision = self._static_costs(ownship, obstacles)
        collision |= static_collision[None, :]
        per_step_cost = dynamic_cost + static_cost[None, :]
        discounts = self.discount_factor ** np.arange(self.horizon_steps)
        cost_samples = np.sum(per_step_cost * discounts[None, :], axis=1)
        if not np.isfinite(cost_samples).all() or np.any(cost_samples < 0.0):
            raise FloatingPointError("short-horizon cost samples are invalid")
        compliance_estimates: list[CandidateComplianceEstimate] = []
        if compliance_contexts is not None:
            if self.candidate_compliance_evaluator is None:
                raise RuntimeError(
                    "candidate compliance requires the Phase 5 COLREGs config"
                )
            for target_id, target in target_samples.items():
                context = compliance_contexts.get(target_id)
                if context is None:
                    raise ValueError(
                        f"missing compliance context for target {target_id!r}"
                    )
                responsibility, phase = context
                compliance_estimates.append(
                    self.candidate_compliance_evaluator.estimate(
                        ownship, target, responsibility, phase
                    )
                )
        diagnostics = None
        if diagnostics_level:
            if diagnostics_level not in {1, 2, 3}:
                raise ValueError("diagnostics_level must be 0, 1, 2, or 3")
            means = {
                target_id: np.array(target.positions.mean(axis=0), copy=True)
                for target_id, target in target_samples.items()
            }
            samples = (
                {target_id: np.array(target.positions, copy=True)
                 for target_id, target in target_samples.items()}
                if diagnostics_level >= 3 else None
            )
            diagnostics = RiskGeometryDiagnostics(
                ownship_positions=np.array(ownship.positions, copy=True),
                target_mean_positions=means,
                target_sample_positions=samples,
            )
        return ShortTermRiskEstimate(
            action_index=ownship.action_index,
            cost_samples=cost_samples,
            upper_tail_cvar=upper_tail_cost_cvar(cost_samples, self.beta),
            predicted_collision_probability=float(
                np.mean(np.any(collision, axis=1))
            ),
            candidate_compliance=tuple(compliance_estimates),
            diagnostics=diagnostics,
        )

    def evaluate_all(
        self,
        observation: SceneObservation,
        seed: int | None = None,
        current_longitudinal_command: float = 0.0,
        current_yaw_rate_command: float = 0.0,
        random_numbers: CommonRandomNumbers | None = None,
        phase_overrides: Mapping[str, EncounterPhase] | None = None,
        compliance_contexts: Mapping[
            str, tuple[OwnshipResponsibility, EncounterPhase]
        ]
        | None = None,
        diagnostics_level: int = 0,
    ) -> tuple[ShortTermRiskEstimate, ...]:
        """Construct `G_H(s,a)` for exactly all fifteen candidate actions."""

        rng = np.random.default_rng(self.default_seed if seed is None else int(seed))
        ownship_trajectories = self.ownship_rollout.rollout_all(
            observation,
            current_longitudinal_command,
            current_yaw_rate_command,
        )
        obstacles = self._body_obstacles_to_world(observation)
        if self.action_conditioned_transition:
            if self.candidate_feature_builder is None:
                raise RuntimeError("candidate feature builder is unavailable")
            if random_numbers is None:
                random_numbers = self.target_sampler.generate_common_random_numbers(
                    len(observation.targets), rng
                )
            conditioned_estimates: list[ShortTermRiskEstimate] = []
            for trajectory in ownship_trajectories:
                candidate_features = self.candidate_feature_builder.build_sequence(
                    observation, trajectory, phase_overrides=phase_overrides
                )
                target_samples, _ = self.target_sampler.sample_all(
                    observation,
                    rng,
                    random_numbers=random_numbers,
                    candidate_features_by_target=candidate_features,
                )
                conditioned_estimates.append(
                    self._evaluate_one(
                        trajectory,
                        target_samples,
                        obstacles,
                        compliance_contexts=compliance_contexts,
                        diagnostics_level=diagnostics_level,
                    )
                )
            estimates = tuple(conditioned_estimates)
        else:
            target_samples, _ = self.target_sampler.sample_all(
                observation, rng, random_numbers=random_numbers
            )
            estimates = tuple(
                self._evaluate_one(
                    trajectory,
                    target_samples,
                    obstacles,
                    compliance_contexts=compliance_contexts,
                    diagnostics_level=diagnostics_level,
                )
                for trajectory in ownship_trajectories
            )
        if len(estimates) != 15:
            raise RuntimeError("Phase 4 must evaluate exactly fifteen candidates")
        return estimates
