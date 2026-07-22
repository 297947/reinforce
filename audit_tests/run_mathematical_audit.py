"""Independent numerical and causal audit driver; production sources are read-only."""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REF = Path(__file__).resolve().parent / "reference"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REF))

from reference_action_transition import action_transition, forward_kl
from reference_belief_update import belief_update, duration_transition, mixture_moments
from reference_cvar import upper_tail_cvar
from reference_decision_gate import decision_gate
from reference_gaussian_likelihood import gaussian_log_likelihood as ref_gaussian
from reference_risk_distribution import (
    collision_probability as ref_collision_probability,
    logsumexp_aggregate,
    scenario_cost,
    single_target,
    static_cost,
)
from reference_safety_cost import (
    actual_safety_cost as ref_actual_cost,
    quantile_huber_mean as ref_quantile_huber,
)
from reference_ship_domain import intrusion as ref_intrusion
from reference_student_t_likelihood import student_t_log_likelihood as ref_student
from reference_switch_probability import joint_and_switch

from acbr_siqn.belief.action_conditioned_transition import ActionConditionedTransitionResidual
from acbr_siqn.belief.duration_model import DurationAwareTransitionModel
from acbr_siqn.belief.future_mode_predictor import ModeSequenceSamples
from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverBelief, ManeuverMode
from acbr_siqn.belief.mode_filters import gaussian_log_likelihood, student_t_log_likelihood
from acbr_siqn.belief.open_set_filter import OpenSetManeuverFilter
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.environment.contracts import ActionDecision, EncounterObservation, SceneObservation, TargetHistory, TargetObservation
from acbr_siqn.environment.target_behaviors import BehaviorContext, UnseenTestBehavior
from acbr_siqn.colregs.candidate_compliance import CandidateComplianceEvaluator
from acbr_siqn.colregs.phase_machine import EncounterPhase
from acbr_siqn.colregs.responsibility import OwnshipResponsibility
from acbr_siqn.policy.decision_gate import DualTimescaleDecisionGate, Phase5DecisionCoordinator
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.safety_iqn import (
    empirical_upper_tail_cvar,
    quantile_huber_loss,
    sample_upper_tail_taus,
)
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.policy.task_dueling_dqn import (
    TaskDuelingDoubleDQN,
    double_dqn_next_values,
)
from acbr_siqn.risk.candidate_features import CandidateEncounterFeatureBuilder
from acbr_siqn.risk.candidate_rollout import CandidateOwnshipRollout, OwnshipTrajectory
from acbr_siqn.risk.cvar import upper_tail_cost_cvar
from acbr_siqn.risk.ship_domain import AsymmetricShipDomain
from acbr_siqn.risk.short_term_risk import ShortTermRiskEvaluator
from acbr_siqn.risk.target_sampler import TargetTrajectorySamples
from acbr_siqn.training.trainer import Phase2Trainer
from acbr_siqn.training.residual_trainer import ActionConditionedResidualTrainer
from acbr_siqn.training.transition_dataset import ModeTransitionDatasetCollector
from acbr_siqn.utils.config import load_config


AUDIT = ROOT / "audit"
EVIDENCE = AUDIT / "evidence"
ATOL64 = 1.0e-8
RTOL64 = 1.0e-6
ATOL32 = 1.0e-5
RTOL32 = 1.0e-4


def errors(reference, production) -> tuple[float, float]:
    reference = np.asarray(reference, dtype=np.float64)
    production = np.asarray(production, dtype=np.float64)
    absolute = float(np.max(np.abs(reference - production)))
    denominator = np.maximum(np.abs(reference), np.finfo(np.float64).tiny)
    relative = float(np.max(np.abs(reference - production) / denominator))
    return absolute, relative


def write_csv(name: str, rows: list[dict[str, object]]) -> None:
    destination = EVIDENCE / name
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def belief_from(probabilities: np.ndarray, state: np.ndarray, covariance: np.ndarray, target_id: str = "target_0", duration: int = 3, switch: float = 0.1) -> ManeuverBelief:
    return ManeuverBelief(
        target_id=target_id,
        mode_probabilities={mode: float(probabilities[index]) for index, mode in enumerate(ALL_MODES)},
        unknown_probability=float(probabilities[-1]),
        switch_probability=float(switch),
        mode_entropy=float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1.0e-300)))),
        state_mean=tuple(float(value) for value in state),
        state_covariance=tuple(tuple(float(value) for value in row) for row in covariance),
        mode_duration=duration,
    )


def scene_from_state(state: np.ndarray, belief: ManeuverBelief, history: list[tuple[float, ...]]) -> SceneObservation:
    x, y, heading, speed, vx, vy = (float(value) for value in state)
    own_velocity = np.asarray([1.0, 0.0])
    relative_position = np.asarray([x, y])
    relative_velocity = np.asarray([vx, vy]) - own_velocity
    distance = float(np.linalg.norm(relative_position))
    return SceneObservation(
        ownship=(0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
        goal_relative=(30.0, 0.0, 30.0, 0.0),
        current_disturbance=(0.0, 0.0),
        static_obstacles=(),
        targets=(TargetObservation(
            target_id=belief.target_id,
            relative_position=(x, y),
            relative_velocity=(float(relative_velocity[0]), float(relative_velocity[1])),
            distance=distance,
            bearing=float(math.atan2(y, x)),
            heading_difference=heading,
            speed=speed,
        ),),
        target_history=(TargetHistory(belief.target_id, tuple(history)),),
        encounters=(EncounterObservation(belief.target_id, "AUDIT", distance, 0.0),),
        belief_summaries=(belief,),
    )


def formula_belief(cfg: dict) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    residual = np.asarray([0.4, -0.2, 0.1, 0.3])
    covariance = np.asarray([[1.2, 0.1, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0], [0.0, 0.0, 0.7, 0.05], [0.0, 0.0, 0.05, 1.1]])
    for formula, reference, production in (
        ("F01", ref_gaussian(residual, covariance), gaussian_log_likelihood(residual, covariance)),
        ("F02", ref_student(residual, covariance, 3.0), student_t_log_likelihood(residual, covariance, 3.0)),
    ):
        absolute, relative = errors(reference, production)
        rows.append({"formula": formula, "reference": reference, "production": production, "max_abs_error": absolute, "max_rel_error": relative, "pass": absolute <= ATOL64 + RTOL64 * abs(reference)})
    large = np.full(4, 12.0)
    gaussian_tail = gaussian_log_likelihood(large, covariance)
    student_tail = student_t_log_likelihood(large, covariance, 3.0)
    rows.append({"formula": "F02_tail", "reference": student_tail, "production": gaussian_tail, "max_abs_error": abs(student_tail - gaussian_tail), "max_rel_error": np.nan, "pass": student_tail > gaussian_tail})

    transition_cfg = cfg["belief"]["transition"]
    durations = np.asarray([7.0, 2.0, 3.0, 4.0, 5.0, 2.0])
    ref_t = duration_transition(durations, transition_cfg["nominal_stay_probability"], transition_cfg["unknown_stay_probability"], transition_cfg["duration_persistence_strength"], transition_cfg["duration_time_constant"], transition_cfg["maximum_stay_probability"], transition_cfg["unknown_entry_weight"], transition_cfg["probability_floor"])
    prod_t = DurationAwareTransitionModel(transition_cfg).matrix(durations)
    absolute, relative = errors(ref_t, prod_t)
    rows.append({"formula": "F03", "reference": json.dumps(ref_t.tolist()), "production": json.dumps(prod_t.tolist()), "max_abs_error": absolute, "max_rel_error": relative, "pass": np.allclose(ref_t, prod_t, atol=ATOL64, rtol=RTOL64)})
    d1 = DurationAwareTransitionModel(transition_cfg).matrix(np.ones(6))
    d9 = DurationAwareTransitionModel(transition_cfg).matrix(np.full(6, 9.0))
    rows.append({"formula": "F03_duration_effect", "reference": "different", "production": float(np.max(np.abs(d1 - d9))), "max_abs_error": 0.0, "max_rel_error": 0.0, "pass": not np.allclose(d1, d9)})

    previous = np.asarray([0.42, 0.17, 0.12, 0.1, 0.09, 0.1])
    likelihood = np.asarray([0.8, 0.15, 0.07, 0.11, 0.22, 0.35])
    prior, posterior = belief_update(previous, prod_t, likelihood)
    joint, switch = joint_and_switch(previous, prod_t, likelihood)
    prod_joint = previous[:, None] * prod_t * likelihood[None, :]
    prod_joint /= prod_joint.sum()
    prod_posterior = prod_joint.sum(axis=0)
    for formula, reference, production in (("F04_prior", prior, previous @ prod_t), ("F04", posterior, prod_posterior), ("F05_joint", joint, prod_joint), ("F05_switch", switch, 1.0 - np.trace(prod_joint))):
        absolute, relative = errors(reference, production)
        rows.append({"formula": formula, "reference": json.dumps(np.asarray(reference).tolist()), "production": json.dumps(np.asarray(production).tolist()), "max_abs_error": absolute, "max_rel_error": relative, "pass": np.allclose(reference, production, atol=ATOL64, rtol=RTOL64)})

    # Exercise the production OpenSetManeuverFilter update itself.  Likelihoods
    # are injected only to make the Bayesian arithmetic deterministic; the
    # independent expected posterior/joint/switch values above do not call a
    # production formula.
    production_filter = OpenSetManeuverFilter(
        "posterior_audit",
        cfg["belief"],
        float(cfg["prediction"]["time_step_seconds"]),
        float(cfg["target_vessels"]["max_acceleration"]),
        float(cfg["target_vessels"]["max_yaw_rate"]),
    )
    production_filter.update(np.asarray([0.0, 0.0, 0.0, 1.0, 1.0, 0.0]))
    production_filter.mode_probabilities = previous.copy()
    production_filter.mode_durations = durations.copy()
    gaussian_logs = [float(np.log(value)) for value in likelihood[:5]]
    with patch(
        "acbr_siqn.belief.open_set_filter.gaussian_log_likelihood",
        side_effect=gaussian_logs,
    ), patch(
        "acbr_siqn.belief.open_set_filter.student_t_log_likelihood",
        return_value=float(np.log(likelihood[5])),
    ):
        direct_belief = production_filter.update(
            np.asarray([0.5, -0.1, 0.0, 1.0, 1.0, 0.0])
        )
    direct_posterior = np.asarray(
        [direct_belief.mode_probabilities[mode] for mode in ALL_MODES]
    )
    for formula, reference, production in (
        ("F04_production_filter", posterior, direct_posterior),
        ("F05_production_filter", switch, direct_belief.switch_probability),
    ):
        absolute, relative = errors(reference, production)
        rows.append(
            {
                "formula": formula,
                "reference": json.dumps(np.asarray(reference).tolist()),
                "production": json.dumps(np.asarray(production).tolist()),
                "max_abs_error": absolute,
                "max_rel_error": relative,
                "pass": np.allclose(reference, production, atol=ATOL64, rtol=RTOL64),
            }
        )

    means = np.arange(24, dtype=np.float64).reshape(6, 4) / 10.0
    covariances = np.stack([np.eye(4) * (index + 1) / 10.0 for index in range(6)])
    ref_mean, ref_cov = mixture_moments(posterior, means, covariances)
    prod_mean = np.sum(posterior[:, None] * means, axis=0)
    prod_cov = sum(posterior[index] * (covariances[index] + np.outer(means[index] - prod_mean, means[index] - prod_mean)) for index in range(6))
    absolute, relative = errors(np.concatenate((ref_mean, ref_cov.ravel())), np.concatenate((prod_mean, prod_cov.ravel())))
    rows.append({"formula": "F06", "reference": json.dumps({"mean": ref_mean.tolist(), "covariance": ref_cov.tolist()}), "production": json.dumps({"mean": prod_mean.tolist(), "covariance": prod_cov.tolist()}), "max_abs_error": absolute, "max_rel_error": relative, "pass": np.allclose(ref_cov, prod_cov, atol=ATOL64, rtol=RTOL64)})
    production_filter.mode_probabilities = posterior.copy()
    for index, mode in enumerate(ALL_MODES):
        production_filter.filters[mode].state_mean = means[index].copy()
        production_filter.filters[mode].state_covariance = covariances[index].copy()
    direct_summary = production_filter._summarize(switch)
    direct_mean = np.asarray(direct_summary.state_mean)
    direct_covariance = np.asarray(direct_summary.state_covariance)
    absolute, relative = errors(
        np.concatenate((ref_mean, ref_cov.ravel())),
        np.concatenate((direct_mean, direct_covariance.ravel())),
    )
    rows.append(
        {
            "formula": "F06_production_filter",
            "reference": json.dumps(
                {"mean": ref_mean.tolist(), "covariance": ref_cov.tolist()}
            ),
            "production": json.dumps(
                {"mean": direct_mean.tolist(), "covariance": direct_covariance.tolist()}
            ),
            "max_abs_error": absolute,
            "max_rel_error": relative,
            "pass": np.allclose(ref_mean, direct_mean, atol=ATOL64, rtol=RTOL64)
            and np.allclose(ref_cov, direct_covariance, atol=ATOL64, rtol=RTOL64),
        }
    )
    return rows, {"transition": prod_t, "posterior": posterior, "switch": switch}


def formula_action_transition(cfg: dict, base: np.ndarray) -> list[dict[str, object]]:
    model = ActionConditionedTransitionResidual(cfg["belief"]["action_conditioned_residual"])
    feature_dim = model.feature_dimension
    features = torch.linspace(-0.8, 0.9, steps=2 * feature_dim, dtype=torch.float32).reshape(2, feature_dim)
    with torch.no_grad():
        first = model.network[0]
        final = model.network[-1]
        first.weight.fill_(0.0)
        first.bias.fill_(0.0)
        first.weight[0, 0] = 1.0
        first.bias[0] = 1.0
        final.weight.fill_(0.0)
        final.bias.fill_(0.0)
        final.weight[:, 0].copy_(torch.linspace(-0.3, 0.3, steps=36))
        production, residual = model(features, torch.as_tensor(base, dtype=torch.float32))
    reference = np.stack([action_transition(base, residual[index].detach().numpy()) for index in range(2)])
    absolute, relative = errors(reference, production.detach().numpy())
    default_model = ActionConditionedTransitionResidual(cfg["belief"]["action_conditioned_residual"])
    with torch.no_grad():
        default_probabilities, default_residual = default_model(features, torch.as_tensor(base, dtype=torch.float32))
    default_reference = np.broadcast_to(base, default_probabilities.shape)
    default_absolute, default_relative = errors(
        default_reference, default_probabilities.numpy()
    )
    return [
        {"case": "formula_with_nonzero_residual", "reference": json.dumps(reference.tolist()), "production": json.dumps(production.detach().numpy().tolist()), "max_abs_error": absolute, "max_rel_error": relative, "forward_kl_reference": forward_kl(reference, np.broadcast_to(base, reference.shape)), "row_sum_error": float(np.max(np.abs(production.sum(dim=2).numpy() - 1.0))), "action_matrix_difference": float(np.max(np.abs(production[0].numpy() - production[1].numpy())))},
        {"case": "zero_initialization_base_recovery", "reference": json.dumps(default_reference.tolist()), "production": json.dumps(default_probabilities.numpy().tolist()), "max_abs_error": default_absolute, "max_rel_error": default_relative, "forward_kl_reference": 0.0, "row_sum_error": float(torch.max(torch.abs(default_probabilities.sum(dim=2) - 1.0))), "action_matrix_difference": float(torch.max(torch.abs(default_probabilities[0] - default_probabilities[1]))), "maximum_residual": float(default_residual.abs().max())},
    ]


def formula_candidate_features(cfg: dict) -> list[dict[str, object]]:
    """Record F08 action/step-indexed candidate features."""

    environment = ACBREnv(copy.deepcopy(cfg), seed=61)
    observation, _ = environment.reset(seed=61)
    rollout = CandidateOwnshipRollout(cfg)
    builder = CandidateEncounterFeatureBuilder(cfg)
    rows: list[dict[str, object]] = []
    for action_index in (0, 4):
        trajectory = rollout.rollout(observation, action_index)
        sequences = builder.build_sequence(observation, trajectory)
        for target_id, sequence in sequences.items():
            for step, feature in enumerate(sequence):
                rows.append(
                    {
                        "action": action_index,
                        "target_id": target_id,
                        "step": step,
                        "predicted_dcpa": feature.predicted_dcpa,
                        "predicted_tcpa": feature.predicted_tcpa,
                        "relative_bearing": feature.relative_bearing,
                        "speed_command": feature.ownship_speed_command,
                        "yaw_rate_command": feature.ownship_yaw_rate_command,
                        "finite": bool(
                            np.isfinite(
                                (
                                    feature.predicted_dcpa,
                                    feature.predicted_tcpa,
                                    feature.relative_bearing,
                                )
                            ).all()
                        ),
                    }
                )
    return rows


def formula_domain(cfg: dict) -> list[dict[str, object]]:
    domain_cfg = cfg["ship_domain"]
    domain = AsymmetricShipDomain(**{key: float(domain_cfg[key]) for key in ("fore", "aft", "port", "starboard")})
    points = {"fore": (3.0, 0.0), "aft": (-1.5, 0.0), "positive_y": (0.0, 2.0), "negative_y": (0.0, -2.0), "outside": (12.0, 0.0)}
    rows = []
    for quadrant, (x, y) in points.items():
        reference = ref_intrusion(x, y, domain.fore, domain.aft, domain.port, domain.starboard)
        # The reference arguments are F11 formal coordinates (starboard +y),
        # while the simulator world frame at heading zero has port at +world-y.
        simulator_world = np.asarray([x, -y])
        production = domain.intrusion_severity(simulator_world, np.zeros(2), 0.0)
        absolute, relative = errors(reference, production)
        rows.append({"quadrant": quadrant, "local_x": x, "local_y": y, "reference_intrusion": reference, "production_intrusion": production, "max_abs_error": absolute, "max_rel_error": relative, "pass": np.isclose(reference, production, atol=ATOL64, rtol=RTOL64)})
    return rows


def formula_short_risk(cfg: dict) -> list[dict[str, object]]:
    evaluator = ShortTermRiskEvaluator(cfg)
    horizon = evaluator.horizon_steps
    samples = evaluator.sample_count
    own_positions = np.stack((np.linspace(0.5, 2.0, horizon), np.zeros(horizon)), axis=1)
    own = OwnshipTrajectory(0, own_positions, np.zeros(horizon), np.ones(horizon), np.tile([1.0, 0.0], (horizon, 1)))
    target_records = {}
    for target_index, offset in enumerate((0.5, -0.7)):
        positions = np.empty((samples, horizon, 2))
        for sample in range(samples):
            positions[sample] = own_positions + np.asarray([0.8 + 0.2 * sample, offset + 0.1 * sample])
        target_records[f"t{target_index}"] = TargetTrajectorySamples(f"t{target_index}", np.zeros((samples, horizon), dtype=np.int64), positions, np.zeros((samples, horizon)), np.ones((samples, horizon)), 0.5)
    production = evaluator._evaluate_one(own, target_records, ())

    target_costs = []
    collision = np.zeros((samples, horizon), dtype=bool)
    for target in target_records.values():
        relative = own_positions[None, :, :] - target.positions
        x = relative[:, :, 0]
        # Convert the simulator's port-positive transverse component to F11's
        # starboard-positive formal coordinate before invoking the reference.
        y = -relative[:, :, 1]
        rx = np.where(x >= 0.0, evaluator.domain.fore, evaluator.domain.aft)
        # F11 specification: positive y is starboard.
        ry = np.where(y >= 0.0, evaluator.domain.starboard, evaluator.domain.port)
        distance = np.sqrt((x / rx) ** 2 + (y / ry) ** 2)
        hit = np.linalg.norm(relative, axis=2) <= evaluator.ownship_radius + target.collision_radius
        target_costs.append(single_target(distance, hit, evaluator.domain_intrusion_cost, evaluator.collision_cost))
        collision |= hit
    reference_dynamic = logsumexp_aggregate(
        np.stack(target_costs), eta=evaluator.logsumexp_eta
    )
    reference_samples = scenario_cost(reference_dynamic, evaluator.discount_factor)
    reference_probability = ref_collision_probability(collision)
    rows = []
    for sample in range(samples):
        rows.append({"case": "two_target_spec_logsumexp", "sample": sample, "reference_scenario_cost": reference_samples[sample], "production_scenario_cost": production.cost_samples[sample], "absolute_error": abs(reference_samples[sample] - production.cost_samples[sample]), "reference_collision_probability": reference_probability, "production_collision_probability": production.predicted_collision_probability})
    a = np.asarray([0, 0, 0, 1, 1], dtype=np.float64)
    b = np.asarray([0, 0, 1, 10, 20], dtype=np.float64)
    rows.append({"case": "F16_A", "sample": -1, "reference_scenario_cost": upper_tail_cvar(a, 0.6), "production_scenario_cost": upper_tail_cost_cvar(a, 0.6), "absolute_error": abs(upper_tail_cvar(a, 0.6) - upper_tail_cost_cvar(a, 0.6)), "reference_collision_probability": np.nan, "production_collision_probability": np.nan})
    rows.append({"case": "F16_B", "sample": -1, "reference_scenario_cost": upper_tail_cvar(b, 0.6), "production_scenario_cost": upper_tail_cost_cvar(b, 0.6), "absolute_error": abs(upper_tail_cvar(b, 0.6) - upper_tail_cost_cvar(b, 0.6)), "reference_collision_probability": np.nan, "production_collision_probability": np.nan})
    domain_distances = np.asarray([0.25, 0.5, 0.75])
    controlled_own_positions = np.zeros((horizon, 2), dtype=np.float64)
    controlled_own_positions[:3, 0] = evaluator.domain.fore * domain_distances
    controlled_own_positions[3:, 0] = evaluator.domain.fore
    controlled_own = OwnshipTrajectory(0, controlled_own_positions, np.zeros(horizon), np.zeros(horizon), np.zeros((horizon, 2)))
    controlled_target = TargetTrajectorySamples(
        "controlled",
        np.zeros((samples, horizon), dtype=np.int64),
        np.zeros((samples, horizon, 2)),
        np.zeros((samples, horizon)),
        np.zeros((samples, horizon)),
        0.5,
    )
    production_target, controlled_collision = evaluator._target_costs(
        controlled_own, controlled_target
    )
    reference_target = single_target(
        domain_distances,
        np.zeros(3, dtype=bool),
        evaluator.domain_intrusion_cost,
        evaluator.collision_cost,
    )
    rows.append({"case": "F12_power", "sample": -1, "reference_scenario_cost": json.dumps(reference_target.tolist()), "production_scenario_cost": json.dumps(production_target[0, :3].tolist()), "absolute_error": float(np.max(np.abs(reference_target - production_target[0, :3]))), "reference_collision_probability": 0.0, "production_collision_probability": float(np.mean(controlled_collision[:, :3]))})
    static_distances = np.asarray([0.5, 1.0, 2.0])
    safe = 2.0
    obstacle_radius = 0.1
    controlled_static_positions = np.zeros((horizon, 2), dtype=np.float64)
    controlled_static_positions[:3, 0] = evaluator.ownship_radius + obstacle_radius + static_distances
    controlled_static_positions[3:, 0] = evaluator.ownship_radius + obstacle_radius + safe
    controlled_static_own = OwnshipTrajectory(0, controlled_static_positions, np.zeros(horizon), np.zeros(horizon), np.zeros((horizon, 2)))
    original_safe = evaluator.static_safety_distance
    evaluator.static_safety_distance = safe
    production_static, static_collision = evaluator._static_costs(
        controlled_static_own,
        ((np.zeros(2), obstacle_radius),),
    )
    evaluator.static_safety_distance = original_safe
    reference_static = static_cost(
        static_distances, safe, evaluator.static_obstacle_cost_weight
    )
    rows.append({"case": "F14_power", "sample": -1, "reference_scenario_cost": json.dumps(reference_static.tolist()), "production_scenario_cost": json.dumps(production_static[:3].tolist()), "absolute_error": float(np.max(np.abs(reference_static - production_static[:3]))), "reference_collision_probability": 0.0, "production_collision_probability": float(np.mean(static_collision[:3]))})
    return rows


def formula_actual_cost(cfg: dict) -> list[dict[str, object]]:
    env = ACBREnv(copy.deepcopy(cfg), seed=901)
    env.reset(seed=901)
    if not env.targets:
        raise RuntimeError("audit scenario requires a target")
    target = env.targets[0]
    target.x = env.ownship.x - 0.5 * float(cfg["ship_domain"]["fore"])
    target.y = env.ownship.y
    target.heading = 0.0
    target.speed = 0.0
    env.ownship.speed = 0.0
    env.current = np.zeros(2)
    for index, other in enumerate(env.targets[1:], start=1):
        other.x = env.ownship.x + 100.0 + index
        other.y = env.ownship.y + 100.0 + index
        other.speed = 0.0
    production = env._safety_breakdown().total
    weights = cfg["safety_cost"]
    # The controlled state has F11 asymmetric-domain distance 0.5 and TCPA=0.
    reference = ref_actual_cost(env._collision_indicator(), 0.5, 99.0, 0.0, weights["collision"], weights["ship_domain_intrusion"], weights["dangerous_cpa"], cfg["short_term_risk"]["dangerous_dcpa"], cfg["short_term_risk"]["cpa_horizon_seconds"])
    rows = [{"case": "formula", "reference_actual_cost": reference, "production_actual_cost": production, "absolute_error": abs(reference - production), "prediction_horizon": cfg["prediction"]["horizon_steps"], "trajectory_samples": cfg["prediction"]["trajectory_samples"], "short_beta": cfg["short_term_risk"]["upper_tail_beta"]}]
    for horizon, sample_count, beta in ((2, 3, 0.5), (9, 31, 0.95)):
        variant = copy.deepcopy(cfg)
        variant["prediction"]["horizon_steps"] = horizon
        variant["prediction"]["trajectory_samples"] = sample_count
        variant["short_term_risk"]["upper_tail_beta"] = beta
        clone = copy.deepcopy(env)
        clone.config = variant
        value = clone._safety_breakdown().total
        rows.append({"case": "prediction_invariance", "reference_actual_cost": production, "production_actual_cost": value, "absolute_error": abs(value - production), "prediction_horizon": horizon, "trajectory_samples": sample_count, "short_beta": beta})
    return rows


def formula_navigation_reward(cfg: dict) -> list[dict[str, object]]:
    """Independent F18 squared normalized physical-command comparison."""

    environment = ACBREnv(copy.deepcopy(cfg), seed=1818)
    environment.reset(seed=1818)
    longitudinal_scale = max(
        abs(float(value))
        for value in cfg["action_space"]["longitudinal_commands"].values()
    )
    yaw_scale = max(
        abs(float(value))
        for value in cfg["action_space"]["yaw_rate_commands"].values()
    )
    weight = float(cfg["reward"]["action_smoothness_scale"])
    cases = (
        ("zero_change", 0.0, 0.0, 0.0, 0.0),
        (
            "half_both_axes",
            0.5 * longitudinal_scale,
            -0.5 * yaw_scale,
            0.0,
            0.0,
        ),
        (
            "full_longitudinal_change",
            longitudinal_scale,
            0.0,
            0.0,
            0.0,
        ),
    )
    rows = []
    for name, applied_longitudinal, applied_yaw, previous_longitudinal, previous_yaw in cases:
        decision = ActionDecision(
            requested_index=0,
            selected_index=0,
            applied_longitudinal_command=applied_longitudinal,
            applied_yaw_rate_command=applied_yaw,
            previous_longitudinal_command=previous_longitudinal,
            previous_yaw_rate_command=previous_yaw,
            switched=True,
            held=False,
            emergency_interruption=False,
        )
        production = environment._navigation_breakdown(
            environment.ownship.distance_to_goal(), decision, False
        ).action_smoothness
        normalized_longitudinal = (
            applied_longitudinal - previous_longitudinal
        ) / longitudinal_scale
        normalized_yaw = (applied_yaw - previous_yaw) / yaw_scale
        reference = -weight * (
            normalized_longitudinal**2 + normalized_yaw**2
        )
        absolute, relative = errors(reference, production)
        rows.append(
            {
                "case": name,
                "reference": reference,
                "production": production,
                "absolute_error": absolute,
                "relative_error": relative,
            }
        )
    return rows


def formula_safety_iqn(cfg: dict) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    costs = torch.tensor([[0.25], [1.5]], dtype=torch.float32)
    transitions = [type("T", (), {"actual_safety_cost": float(value)})() for value in costs[:, 0]]
    extracted = Phase2Trainer.immediate_safety_costs(transitions)
    gamma = 0.97
    bootstrap = torch.tensor([[1.0], [0.0]])
    next_quantiles = torch.tensor([[[1.0], [2.0], [3.0]], [[5.0], [6.0], [7.0]]])
    production = costs.unsqueeze(1) + gamma * bootstrap.unsqueeze(1) * next_quantiles
    reference = costs.numpy()[:, None, :] + gamma * bootstrap.numpy()[:, None, :] * next_quantiles.numpy()
    absolute, relative = errors(reference, production.numpy())
    target_rows = [{"case": "bellman_target", "reference_target": json.dumps(reference.tolist()), "production_target": json.dumps(production.numpy().tolist()), "max_abs_error": absolute, "max_rel_error": relative, "immediate_extracted": json.dumps(extracted.numpy().tolist()), "uses_actual_cost": np.allclose(extracted.numpy(), costs.numpy())}]
    predicted = torch.tensor(
        [[[0.2], [1.1], [1.7]], [[-0.3], [0.4], [2.2]]], dtype=torch.float32
    )
    targets = torch.tensor(
        [[[0.0], [0.8], [1.5], [3.0]], [[-0.1], [0.2], [1.4], [2.8]]],
        dtype=torch.float32,
    )
    fractions = torch.tensor(
        [[[0.1], [0.5], [0.9]], [[0.2], [0.6], [0.95]]], dtype=torch.float32
    )
    reference_loss = ref_quantile_huber(
        predicted.numpy(), targets.numpy(), fractions.numpy(), 1.0
    )
    production_loss = float(
        quantile_huber_loss(predicted, targets, fractions, kappa=1.0)
    )
    target_rows.append(
        {
            "case": "quantile_huber_reduction",
            "reference_target": reference_loss,
            "production_target": production_loss,
            "max_abs_error": abs(reference_loss - production_loss),
            "max_rel_error": abs(reference_loss - production_loss)
            / max(abs(reference_loss), np.finfo(np.float64).tiny),
            "immediate_extracted": "not applicable",
            "uses_actual_cost": True,
            "predicted_tau_count": predicted.shape[1],
            "production_to_reference_ratio": production_loss / reference_loss,
        }
    )
    generator = torch.Generator().manual_seed(1234)
    taus = sample_upper_tail_taus(4, 64, cfg["safety_iqn"]["upper_tail_beta"], generator=generator)
    cvar_rows = [{"beta": cfg["safety_iqn"]["upper_tail_beta"], "tau_min": float(taus.min()), "tau_max": float(taus.max()), "all_in_upper_tail": bool(torch.all(taus >= cfg["safety_iqn"]["upper_tail_beta"]) and torch.all(taus <= 1.0)), "reference_cvar_B": upper_tail_cvar(np.asarray([0, 0, 1, 10, 20]), 0.6), "production_cvar_B": float(empirical_upper_tail_cvar(torch.tensor([0.0, 0.0, 1.0, 10.0, 20.0]), 0.6))}]
    return target_rows, cvar_rows


def formula_task_dqn(cfg: dict) -> list[dict[str, object]]:
    """Independently evaluate the dueling identity and Double-DQN selector."""

    torch.manual_seed(20260722)
    head = TaskDuelingDoubleDQN(
        scene_embedding_dimension=5,
        hidden_dimension=7,
        action_count=int(cfg["task_network"]["action_count"]),
    )
    embedding = torch.linspace(-1.0, 1.0, steps=10).reshape(2, 5)
    with torch.no_grad():
        value = head.value_stream(embedding)
        advantage = head.advantage_stream(embedding)
        production = head(embedding)
    reference = value.numpy() + advantage.numpy() - advantage.numpy().mean(
        axis=1, keepdims=True
    )
    absolute, relative = errors(reference, production.numpy())
    online = torch.tensor([[1.0, 4.0, 2.0], [5.0, -1.0, 3.0]])
    target = torch.tensor([[10.0, 20.0, 30.0], [7.0, 8.0, 9.0]])
    production_next = double_dqn_next_values(online, target).numpy()
    reference_next = np.asarray([[20.0], [7.0]])
    next_absolute, next_relative = errors(reference_next, production_next)
    return [
        {
            "case": "dueling_combination",
            "reference": json.dumps(reference.tolist()),
            "production": json.dumps(production.numpy().tolist()),
            "shape": json.dumps(list(production.shape)),
            "max_abs_error": absolute,
            "max_rel_error": relative,
            "pass": np.allclose(reference, production.numpy(), atol=ATOL32, rtol=RTOL32)
            and production.shape == (2, 15),
        },
        {
            "case": "double_dqn_selection_evaluation",
            "reference": json.dumps(reference_next.tolist()),
            "production": json.dumps(production_next.tolist()),
            "shape": json.dumps(list(production_next.shape)),
            "max_abs_error": next_absolute,
            "max_rel_error": next_relative,
            "pass": np.array_equal(reference_next, production_next),
        },
    ]


def formula_gate(cfg: dict) -> list[dict[str, object]]:
    gate_cfg = cfg["safety_gate"]
    production_gate = DualTimescaleDecisionGate(gate_cfg)
    cases = [
        ("intersection_high_unsafe_q", [1.0, 3.0, 1.0], [0.1, 0.1, 0.1], [2.0, 0.5, 0.5], [0.0, 0.0, 0.0], [1000.0, 900.0, 10.0]),
        ("colregs_then_q", [1.0, 1.0, 1.0], [0.1, 0.1, 0.1], [0.5, 0.5, 0.5], [0.0, 0.8, 0.0], [1.0, 1000.0, 9.0]),
        ("empty_safe", [4.0, 3.0, 5.0], [0.4, 0.3, 0.8], [2.0, 1.5, 3.0], [0.0, 0.0, 0.0], [1000.0, 1.0, 2.0]),
    ]
    rows = []
    for name, short, collision, long, rules, q in cases:
        reference = decision_gate(np.asarray(short), np.asarray(collision), np.asarray(long), np.asarray(rules), np.asarray(q), gate_cfg["short_term_cvar_threshold"], gate_cfg["collision_probability_threshold"], gate_cfg["long_term_cvar_threshold"], gate_cfg["rule_score_tolerance"])
        production = production_gate.select(short, collision, long, rules, q)
        rows.append({"case": name, "reference_selected": reference["selected"], "production_selected": production.selected_action, "reference_short": json.dumps(np.flatnonzero(reference["short"]).tolist()), "production_short": json.dumps(production.short_term_safe_actions), "reference_long": json.dumps(np.flatnonzero(reference["long"]).tolist()), "production_long": json.dumps(production.long_term_safe_actions), "reference_safe": json.dumps(np.flatnonzero(reference["safe"]).tolist()), "production_safe": json.dumps(production.safe_actions), "reference_normalized": json.dumps(reference["normalized"].tolist()), "production_normalized": json.dumps(production.maximum_normalized_violation), "pass": reference["selected"] == production.selected_action and tuple(np.flatnonzero(reference["safe"])) == production.safe_actions})
    return rows


def formula_candidate_compliance(cfg: dict) -> list[dict[str, object]]:
    """Canonical F29 cases for the documented trajectory indicator."""

    evaluator = CandidateComplianceEvaluator(cfg["colregs"])
    horizon = 5
    ownship = OwnshipTrajectory(
        action_index=0,
        positions=np.column_stack((np.arange(horizon, dtype=float), np.zeros(horizon))),
        headings=np.zeros(horizon),
        speeds=np.ones(horizon),
        velocities=np.column_stack((np.ones(horizon), np.zeros(horizon))),
    )

    def target(headings: np.ndarray, y: np.ndarray) -> TargetTrajectorySamples:
        samples = headings.shape[0]
        x = np.broadcast_to(np.linspace(2.0, 6.0, horizon), (samples, horizon))
        return TargetTrajectorySamples(
            "target_0",
            np.zeros((samples, horizon), dtype=np.int64),
            np.stack((x, np.broadcast_to(y, (samples, horizon))), axis=2),
            headings,
            np.ones((samples, horizon)),
            0.8,
        )

    cases = (
        (
            "stand_on_early_starboard",
            target(
                np.asarray([[0.0, -0.2, -0.3, -0.3, -0.3]] * 2),
                np.asarray([1.0, 1.5, 2.5, 4.0, 6.0]),
            ),
            OwnshipResponsibility.STAND_ON,
            EncounterPhase.NORMAL_MANEUVER,
            1.0,
        ),
        (
            "stand_on_late_port",
            target(
                np.asarray([[0.0, 0.0, 0.0, 0.2, 0.3]] * 2),
                np.ones(horizon),
            ),
            OwnshipResponsibility.STAND_ON,
            EncounterPhase.NORMAL_MANEUVER,
            0.0,
        ),
        (
            "no_risk_phase",
            target(np.asarray([[0.0, 0.2, 0.3, 0.3, 0.3]] * 2), np.ones(horizon)),
            OwnshipResponsibility.STAND_ON,
            EncounterPhase.NO_RISK,
            1.0,
        ),
    )
    rows = []
    for name, sampled_target, responsibility, phase, reference in cases:
        production = evaluator.evaluate(
            ownship, sampled_target, responsibility, phase
        )
        absolute, relative = errors(reference, production)
        rows.append(
            {
                "case": name,
                "reference": reference,
                "production": production,
                "absolute_error": absolute,
                "relative_error": relative,
                "responsibility": responsibility.value,
                "phase": phase.value,
            }
        )
    return rows


def phase8_conformance_summary(
    domain_rows: list[dict[str, object]],
    risk_rows: list[dict[str, object]],
    actual_rows: list[dict[str, object]],
    iqn_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Summarize F11-F14/F19/F21 against unchanged independent references."""

    def result_row(
        formula: str,
        reference: object,
        production: object,
        *,
        float32: bool = False,
    ) -> dict[str, object]:
        absolute, relative = errors(reference, production)
        atol = ATOL32 if float32 else ATOL64
        rtol = RTOL32 if float32 else RTOL64
        return {
            "formula": formula,
            "status": "PASS"
            if np.allclose(reference, production, atol=atol, rtol=rtol)
            else "FAIL",
            "reference": json.dumps(np.asarray(reference).tolist()),
            "production": json.dumps(np.asarray(production).tolist()),
            "max_abs_error": absolute,
            "max_rel_error": relative,
            "atol": atol,
            "rtol": rtol,
        }

    risk_by_case = {str(row["case"]): row for row in risk_rows}
    f13_rows = [
        row for row in risk_rows if row["case"] == "two_target_spec_logsumexp"
    ]
    f19_formula = [row for row in actual_rows if row["case"] == "formula"]
    f21_reduction = [
        row for row in iqn_rows if row["case"] == "quantile_huber_reduction"
    ]
    return [
        result_row(
            "F11",
            [row["reference_intrusion"] for row in domain_rows],
            [row["production_intrusion"] for row in domain_rows],
        ),
        result_row(
            "F12",
            json.loads(str(risk_by_case["F12_power"]["reference_scenario_cost"])),
            json.loads(str(risk_by_case["F12_power"]["production_scenario_cost"])),
        ),
        result_row(
            "F13",
            [row["reference_scenario_cost"] for row in f13_rows],
            [row["production_scenario_cost"] for row in f13_rows],
        ),
        result_row(
            "F14",
            json.loads(str(risk_by_case["F14_power"]["reference_scenario_cost"])),
            json.loads(str(risk_by_case["F14_power"]["production_scenario_cost"])),
        ),
        result_row(
            "F19",
            [row["reference_actual_cost"] for row in f19_formula],
            [row["production_actual_cost"] for row in f19_formula],
        ),
        result_row(
            "F21",
            [row["reference_target"] for row in f21_reduction],
            [row["production_target"] for row in f21_reduction],
            float32=True,
        ),
    ]


def causal_tests(cfg: dict) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    belief_cfg = cfg["belief"]
    dt = float(cfg["prediction"]["time_step_seconds"])
    filter_model = OpenSetManeuverFilter("target_0", belief_cfg, dt, cfg["target_vessels"]["max_acceleration"], cfg["target_vessels"]["max_yaw_rate"])
    position = np.asarray([8.0, 1.0])
    heading = math.pi
    speed = 1.0
    history: list[tuple[float, ...]] = []
    risk_evaluator = ShortTermRiskEvaluator(cfg, action_conditioned_model=ActionConditionedTransitionResidual(belief_cfg["action_conditioned_residual"]))
    last_scene = None
    c01_records = []
    for step in range(1, 31):
        true_mode = "CV" if step <= 20 else "CT_RIGHT"
        yaw = 0.0 if step <= 20 else -float(cfg["target_vessels"]["max_yaw_rate"])
        heading += yaw * dt
        velocity = speed * np.asarray([math.cos(heading), math.sin(heading)])
        position += velocity * dt
        state = np.asarray([position[0], position[1], heading, speed, velocity[0], velocity[1]])
        history.append(tuple(float(value) for value in state))
        belief = filter_model.update(state)
        scene = scene_from_state(state, belief, history)
        estimates = risk_evaluator.evaluate_all(scene, seed=700 + step)
        cvars = [item.upper_tail_cvar for item in estimates]
        probabilities = [item.predicted_collision_probability for item in estimates]
        selected = int(np.argmin(cvars))
        c01_records.append((step, true_mode, belief, cvars, probabilities, selected))
        last_scene = scene
    before = c01_records[18]
    after = c01_records[-1]
    # Ignore filter initialization/transient ambiguity.  After the first four
    # observations, the maximum switch posterior must lie near the scripted
    # step-21 change.
    switch_peak_step = max(
        c01_records[4:], key=lambda item: item[2].switch_probability
    )[0]
    # Hold kinematics, covariance, duration, RNG and the action set fixed while
    # changing only the mode posterior.  This removes the confounding in a
    # simple before/after trajectory comparison.
    controlled_covariance = np.eye(4) * 1.0e-4
    cv_probabilities = np.full(6, 1.0e-6)
    cv_probabilities[0] = 1.0 - 5.0e-6
    turn_probabilities = np.full(6, 1.0e-6)
    turn_probabilities[4] = 1.0 - 5.0e-6
    controlled_states = (
        np.asarray([4.5, 0.8, math.pi, 1.0, -1.0, 0.0]),
        np.asarray([4.0, -2.0, math.pi / 2.0, 1.0, 0.0, 1.0]),
        np.asarray([4.0, 2.0, -math.pi / 2.0, 1.0, 0.0, -1.0]),
        np.asarray([5.0, 0.0, math.pi, 1.0, -1.0, 0.0]),
    )
    posterior_only_ranking_changed = False
    posterior_only_risk_delta = 0.0
    cv_values = np.zeros(15)
    turn_values = np.zeros(15)
    controlled_state = controlled_states[0]
    for candidate_state in controlled_states:
        controlled_mean = candidate_state[[0, 1, 4, 5]]
        cv_belief = belief_from(
            cv_probabilities, controlled_mean, controlled_covariance, duration=8
        )
        turn_belief = belief_from(
            turn_probabilities, controlled_mean, controlled_covariance, duration=8
        )
        controlled_history = [tuple(float(value) for value in candidate_state)]
        cv_scene = scene_from_state(candidate_state, cv_belief, controlled_history)
        turn_scene = scene_from_state(candidate_state, turn_belief, controlled_history)
        cv_risk = risk_evaluator.evaluate_all(cv_scene, seed=1771)
        turn_risk = risk_evaluator.evaluate_all(turn_scene, seed=1771)
        cv_values = np.asarray([item.upper_tail_cvar for item in cv_risk])
        turn_values = np.asarray([item.upper_tail_cvar for item in turn_risk])
        posterior_only_risk_delta = float(np.max(np.abs(cv_values - turn_values)))
        posterior_only_ranking_changed = tuple(np.argsort(cv_values)) != tuple(
            np.argsort(turn_values)
        )
        controlled_state = candidate_state
        if posterior_only_ranking_changed:
            break
    c01_pass = (
        after[2].mode_probabilities[ManeuverMode.CT_RIGHT]
        > before[2].mode_probabilities[ManeuverMode.CT_RIGHT]
        and posterior_only_risk_delta > 0.0
        and posterior_only_ranking_changed
        and abs(switch_peak_step - 21) <= 2
    )
    rows.append({"test": "C01", "status": "PASS" if c01_pass else "FAIL", "metric_1": before[2].mode_probabilities[ManeuverMode.CV], "metric_2": after[2].mode_probabilities[ManeuverMode.CV], "metric_3": after[2].mode_probabilities[ManeuverMode.CT_RIGHT], "details": json.dumps({"switch_peak_step": switch_peak_step, "posterior_only_state": controlled_state.tolist(), "posterior_only_risk_delta": posterior_only_risk_delta, "posterior_only_ranking_changed": posterior_only_ranking_changed, "posterior_only_cv_cvar": cv_values.tolist(), "posterior_only_ct_right_cvar": turn_values.tolist(), "selected_before": before[5], "selected_after": after[5], "trace": [{"step": item[0], "true_mode": item[1], "p_cv": item[2].mode_probabilities[ManeuverMode.CV], "p_ct_right": item[2].mode_probabilities[ManeuverMode.CT_RIGHT], "p_unknown": item[2].unknown_probability, "switch": item[2].switch_probability, "entropy": item[2].mode_entropy, "short_cvar": item[3], "collision_probability": item[4], "selected": item[5]} for item in c01_records]})})

    outlier_filter = OpenSetManeuverFilter("target_0", belief_cfg, dt, cfg["target_vessels"]["max_acceleration"], cfg["target_vessels"]["max_yaw_rate"])
    states = []
    for step in range(40):
        x = float(step) * dt
        state = np.asarray([x, 0.0, 0.0, 1.0, 1.0, 0.0])
        if step == 10:
            state[[0, 1]] += np.asarray([5.0, -4.0])
        states.append(outlier_filter.update(state))
    final_probabilities = states[-1].mode_probabilities
    recovered = (
        max(final_probabilities, key=final_probabilities.get) is ManeuverMode.CV
        and final_probabilities[ManeuverMode.CV] > states[10].mode_probabilities[ManeuverMode.CV]
        and states[-1].unknown_probability < states[10].unknown_probability
    )
    rows.append({"test": "C02", "status": "PASS" if recovered else "FAIL", "metric_1": states[9].unknown_probability, "metric_2": states[10].unknown_probability, "metric_3": states[-1].mode_probabilities[ManeuverMode.CV], "details": json.dumps({"final_unknown": states[-1].unknown_probability, "final_dominant": max(final_probabilities, key=final_probabilities.get).value, "steps_after_outlier": 29})})

    unseen_filter = OpenSetManeuverFilter("target_0", belief_cfg, dt, cfg["target_vessels"]["max_acceleration"], cfg["target_vessels"]["max_yaw_rate"])
    unseen_behavior = UnseenTestBehavior(
        cfg["target_vessels"]["max_acceleration"],
        cfg["target_vessels"]["max_yaw_rate"],
        acceleration_frequency=0.31,
        yaw_frequency=0.17,
    )
    unseen_beliefs = []
    unseen_risks = []
    position = np.asarray([7.0, 0.8])
    heading = math.pi
    speed = 1.0
    unseen_history: list[tuple[float, ...]] = []
    for step in range(16):
        velocity = speed * np.asarray([math.cos(heading), math.sin(heading)])
        command = unseen_behavior.command(
            BehaviorContext(
                step_index=step,
                target_position=tuple(position),
                target_velocity=tuple(velocity),
                target_heading=heading,
                target_speed=speed,
                ownship_position=(0.0, 0.0),
                ownship_velocity=(1.0, 0.0),
                ownship_heading=0.0,
            )
        )
        speed = float(np.clip(speed + command.acceleration * dt, 0.0, 2.0))
        heading += command.yaw_rate * dt
        velocity = speed * np.asarray([math.cos(heading), math.sin(heading)])
        position += velocity * dt
        state = np.asarray([*position, heading, speed, *velocity])
        unseen_history.append(tuple(float(value) for value in state))
        belief = unseen_filter.update(state)
        unseen_beliefs.append(belief)
        scene = scene_from_state(state, belief, unseen_history)
        estimates = risk_evaluator.evaluate_all(scene, seed=1881)
        unseen_risks.append(float(estimates[7].upper_tail_cvar))
    held_out = "UNSEEN_TEST_BEHAVIOR" in cfg["evaluation"]["behavior_family_split"]["test_unseen"] and "UNSEEN_TEST_BEHAVIOR" not in cfg["evaluation"]["behavior_family_split"]["train"]
    posterior_stress = (
        max(item.unknown_probability for item in unseen_beliefs[5:])
        > unseen_beliefs[0].unknown_probability
        or max(item.mode_entropy for item in unseen_beliefs[5:])
        > unseen_beliefs[0].mode_entropy
    )
    risk_increased = max(unseen_risks[5:]) > unseen_risks[0]
    rows.append({"test": "C03", "status": "PASS" if held_out and posterior_stress and risk_increased else "FAIL", "metric_1": unseen_beliefs[0].unknown_probability, "metric_2": max(item.unknown_probability for item in unseen_beliefs), "metric_3": max(unseen_risks) - unseen_risks[0], "details": json.dumps({"held_out_generator": held_out, "initial_entropy": unseen_beliefs[0].mode_entropy, "maximum_entropy": max(item.mode_entropy for item in unseen_beliefs), "neutral_action_risk": unseen_risks, "scientific_generalization_claim": False})})

    assert last_scene is not None
    data_config = cfg["training"]["action_conditioned_data"]
    transition_dataset = ModeTransitionDatasetCollector(
        cfg, device="cpu"
    ).collect(
        data_config["smoke_scenarios"],
        data_config["smoke_seeds"],
        episodes_per_scenario=int(
            data_config["smoke_episodes_per_scenario"]
        ),
    )
    residual_trainer = ActionConditionedResidualTrainer(cfg, device="cpu")
    residual_result = residual_trainer.train_dataset(
        transition_dataset,
        updates=max(100, int(data_config["smoke_updates"])),
    )
    model = residual_trainer.model
    c04_config = copy.deepcopy(cfg)
    c04_config["prediction"]["trajectory_samples"] = 1024
    evaluator = ShortTermRiskEvaluator(
        c04_config, action_conditioned_model=model
    )
    trajectories = evaluator.ownship_rollout.rollout_all(last_scene)
    builder = CandidateEncounterFeatureBuilder(cfg)
    random_numbers = evaluator.target_sampler.generate_common_random_numbers(1, np.random.default_rng(808))
    action_records = []
    for trajectory in (trajectories[0], trajectories[4], trajectories[10], trajectories[14]):
        feature_sequence = builder.build_sequence(
            last_scene, trajectory
        )["target_0"]
        samples, _ = evaluator.target_sampler.sample_all(last_scene, np.random.default_rng(808), random_numbers=random_numbers, candidate_features_by_target={"target_0": feature_sequence})
        target = samples["target_0"]
        base_durations = np.ones(6); base_durations[0] = last_scene.belief_summaries[0].mode_duration
        matrices = np.stack([
            evaluator.target_sampler.mode_predictor.matrix(
                base_durations, feature
            )
            for feature in feature_sequence
        ])
        estimate = evaluator._evaluate_one(trajectory, samples, ())
        action_records.append({"action": trajectory.action_index, "step_features": model.feature_encoder.encode_many(feature_sequence).tolist(), "matrices": matrices.tolist(), "mode_frequency": np.bincount(target.mode_indices.ravel(), minlength=6).tolist(), "trajectory_mean": target.positions.mean(axis=(0, 1)).tolist(), "trajectory_covariance": np.cov(target.positions.reshape(-1, 2), rowvar=False).tolist(), "risk": estimate.upper_tail_cvar})
    matrix_difference = max(np.max(np.abs(np.asarray(action_records[0]["matrices"]) - np.asarray(item["matrices"]))) for item in action_records[1:])
    target_difference = max(np.max(np.abs(np.asarray(action_records[0]["trajectory_mean"]) - np.asarray(item["trajectory_mean"]))) for item in action_records[1:])
    c04_pass = (
        model.has_supervised_updates
        and residual_result.optimizer_steps > 0
        and matrix_difference > 0.0
        and target_difference > 0.0
    )
    rows.append({"test": "C04", "status": "PASS" if c04_pass else "FAIL", "metric_1": matrix_difference, "metric_2": target_difference, "metric_3": max(item["risk"] for item in action_records) - min(item["risk"] for item in action_records), "details": json.dumps({"optimizer_steps": residual_result.optimizer_steps, "dataset_version": transition_dataset.version, "dataset_records": len(transition_dataset.records), "requested_executed_mismatches": sum(record.requested_action_index != record.action_index for record in transition_dataset.records), "actions": action_records})})

    gate = DualTimescaleDecisionGate(cfg["safety_gate"])
    c05 = gate.select([1.0, 3.0, 1.0], [0.1, 0.1, 0.1], [2.0, 0.5, 0.5], [0, 0, 0], [100, 90, 10])
    rows.append({"test": "C05", "status": "PASS" if c05.selected_action == 2 else "FAIL", "metric_1": c05.selected_action, "metric_2": json.dumps(c05.safe_actions), "metric_3": 2, "details": "dual-gate intersection injection"})
    c06 = gate.select([1, 1, 1], [0.1, 0.1, 0.1], [0.5, 0.5, 0.5], [0, 0.8, 0], [1, 1000, 9])
    rows.append({"test": "C06", "status": "PASS" if c06.selected_action == 2 else "FAIL", "metric_1": c06.selected_action, "metric_2": json.dumps(c06.rule_eligible_actions), "metric_3": 2, "details": "rule-preferred restriction"})
    c07 = gate.select([4, 3, 5], [0.4, 0.3, 0.8], [2, 1.5, 3], [0, 0, 0], [1000, 1, 2])
    rows.append({"test": "C07", "status": "PASS" if c07.selected_action == int(np.argmin(c07.maximum_normalized_violation)) else "FAIL", "metric_1": c07.selected_action, "metric_2": json.dumps(c07.maximum_normalized_violation), "metric_3": int(np.argmin(c07.maximum_normalized_violation)), "details": "empty-set normalized max"})

    actual_rows = formula_actual_cost(cfg)
    invariant = max(float(item["absolute_error"]) for item in actual_rows if item["case"] == "prediction_invariance")
    rows.append({"test": "C08", "status": "PASS" if invariant <= ATOL64 else "FAIL", "metric_1": invariant, "metric_2": actual_rows[0]["production_actual_cost"], "metric_3": len(actual_rows) - 1, "details": "fixed realized state; changed H, L and beta"})

    # C09 uses a close head-on scene and common random numbers so each upstream
    # intervention can be propagated through the real target sampler and G_H.
    c09_cfg = copy.deepcopy(cfg)
    c09_cfg["belief"]["action_conditioned_transition"] = False
    c09_cfg["belief"]["action_conditioned_residual"]["enabled"] = False
    c09_cfg["prediction"]["horizon_steps"] = 12
    c09_cfg["prediction"]["trajectory_samples"] = 256
    c09_state = np.asarray([5.0, 0.0, math.pi, 1.0, -1.0, 0.0])
    c09_covariance = np.eye(4) * 1.0e-8
    cv_belief = belief_from(
        np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.asarray([5.0, 0.0, -1.0, 0.0]),
        c09_covariance,
    )
    right_belief = belief_from(
        np.asarray([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        np.asarray([5.0, 0.0, -1.0, 0.0]),
        c09_covariance,
    )
    cv_scene = scene_from_state(c09_state, cv_belief, [tuple(c09_state)])
    right_scene = scene_from_state(c09_state, right_belief, [tuple(c09_state)])
    c09_evaluator = ShortTermRiskEvaluator(c09_cfg)
    c09_task_q = np.zeros(15)
    c09_task_q[0] = 100.0
    c09_task_q[14] = 10.0

    def downstream_action(estimates):
        return gate.select(
            [item.upper_tail_cvar for item in estimates],
            [item.predicted_collision_probability for item in estimates],
            np.zeros(15),
            np.zeros(15),
            c09_task_q,
        ).selected_action

    belief_cv = c09_evaluator.evaluate_all(cv_scene, seed=1)
    belief_right = c09_evaluator.evaluate_all(right_scene, seed=1)
    belief_actions = (downstream_action(belief_cv), downstream_action(belief_right))
    belief_risk_delta = float(
        np.max(
            np.abs(
                np.asarray([item.upper_tail_cvar for item in belief_cv])
                - np.asarray([item.upper_tail_cvar for item in belief_right])
            )
        )
    )

    def fixed_mode_sequences(mode):
        mode_index = ALL_MODES.index(mode)

        def sample(_belief, sample_count, horizon_steps, **_kwargs):
            return ModeSequenceSamples(
                np.full((sample_count, horizon_steps), mode_index, dtype=np.int64)
            )

        return sample

    with patch.object(
        c09_evaluator.target_sampler.mode_predictor,
        "sample_sequences",
        side_effect=fixed_mode_sequences(ManeuverMode.CV),
    ):
        transition_cv = c09_evaluator.evaluate_all(cv_scene, seed=2)
    with patch.object(
        c09_evaluator.target_sampler.mode_predictor,
        "sample_sequences",
        side_effect=fixed_mode_sequences(ManeuverMode.CT_RIGHT),
    ):
        transition_right = c09_evaluator.evaluate_all(cv_scene, seed=2)
    transition_actions = (
        downstream_action(transition_cv),
        downstream_action(transition_right),
    )
    transition_trajectory_delta = float(
        np.max(
            np.abs(
                np.asarray([item.upper_tail_cvar for item in transition_cv])
                - np.asarray([item.upper_tail_cvar for item in transition_right])
            )
        )
    )

    sample_count = c09_evaluator.sample_count
    horizon = c09_evaluator.horizon_steps
    action_zero_trajectory = c09_evaluator.ownship_rollout.rollout_all(cv_scene)[0]

    def sampled_estimates(positions):
        controlled = TargetTrajectorySamples(
            "target_0",
            np.zeros((sample_count, horizon), dtype=np.int64),
            positions,
            np.zeros((sample_count, horizon)),
            np.ones((sample_count, horizon)),
            0.8,
        )

        def sample_all(*_args, **kwargs):
            return {"target_0": controlled}, kwargs.get("random_numbers")

        with patch.object(
            c09_evaluator.target_sampler, "sample_all", side_effect=sample_all
        ):
            return c09_evaluator.evaluate_all(cv_scene, seed=3)

    sampler_safe = sampled_estimates(
        np.full((sample_count, horizon, 2), 100.0)
    )
    sampler_collision = sampled_estimates(
        np.broadcast_to(
            action_zero_trajectory.positions, (sample_count, horizon, 2)
        ).copy()
    )
    sampler_actions = (
        downstream_action(sampler_safe),
        downstream_action(sampler_collision),
    )
    sampler_risk_delta = float(
        np.max(
            np.abs(
                np.asarray([item.upper_tail_cvar for item in sampler_safe])
                - np.asarray(
                    [item.upper_tail_cvar for item in sampler_collision]
                )
            )
        )
    )

    # Direct output interventions verify the three final decision consumers.
    baseline_gate = gate.select([0] * 15, [0] * 15, [0] * 15, [0] * 15, [1000] + [0] * 14)
    short_mut = gate.select([99] + [0] * 14, [1] + [0] * 14, [0] * 15, [0] * 15, [1000] + [0] * 14)
    long_mut = gate.select([0] * 15, [0] * 15, [99] + [0] * 14, [0] * 15, [1000] + [0] * 14)
    rule_mut = gate.select([0] * 15, [0] * 15, [0] * 15, [1] + [0] * 14, [1000] + list(range(14)))
    q_mut = gate.select([0] * 15, [0] * 15, [0] * 15, [0] * 15, list(range(15)))
    active = (
        belief_risk_delta > 0.0
        and belief_actions[0] != belief_actions[1]
        and transition_trajectory_delta > 0.0
        and transition_actions[0] != transition_actions[1]
        and sampler_risk_delta > 0.0
        and sampler_actions[0] != sampler_actions[1]
        and all(
            result.selected_action != baseline_gate.selected_action
            for result in (short_mut, long_mut, rule_mut)
        )
        and q_mut.selected_action == 14
    )
    alignment_env = ACBREnv(copy.deepcopy(cfg), seed=1991)
    alignment_env.reset(seed=1991)
    requested_non_neutral = 0
    alignment = alignment_env.command_controller.decide(
        requested_non_neutral, emergency=False
    )
    rows.append({"test": "C09", "status": "PASS" if active else "FAIL", "metric_1": belief_risk_delta, "metric_2": max(transition_trajectory_delta, sampler_risk_delta), "metric_3": json.dumps({"belief_actions": belief_actions, "transition_actions": transition_actions, "sampler_actions": sampler_actions, "baseline_action": baseline_gate.selected_action, "short_mutation_action": short_mut.selected_action, "long_mutation_action": long_mut.selected_action, "colregs_mutation_action": rule_mut.selected_action, "task_q_mutation_action": q_mut.selected_action}), "details": json.dumps({"isolated_runtime_outputs": ["belief", "future_transition", "trajectory_sampler", "short_term_risk", "safety_iqn_risk", "colregs_score", "task_q"], "first_request_action": requested_non_neutral, "first_executed_action": alignment.selected_index, "first_request_held_by_hysteresis": alignment.held, "dataset_alignment_implication": "dataset v2 stores requested and executed actions plus applied commands separately"})})
    return rows


def main() -> int:
    AUDIT.mkdir(exist_ok=True)
    EVIDENCE.mkdir(exist_ok=True)
    cfg = load_config(ROOT / "config" / "acbr_siqn" / "phase7_training_evaluation.json")
    belief_rows, belief_data = formula_belief(cfg)
    action_rows = formula_action_transition(cfg, belief_data["transition"])
    feature_rows = formula_candidate_features(cfg)
    domain_rows = formula_domain(cfg)
    risk_rows = formula_short_risk(cfg)
    navigation_rows = formula_navigation_reward(cfg)
    actual_rows = formula_actual_cost(cfg)
    task_rows = formula_task_dqn(cfg)
    iqn_rows, cvar_rows = formula_safety_iqn(cfg)
    gate_rows = formula_gate(cfg)
    compliance_rows = formula_candidate_compliance(cfg)
    causal_rows = causal_tests(cfg)
    phase8_rows = phase8_conformance_summary(
        domain_rows, risk_rows, actual_rows, iqn_rows
    )
    write_csv("F01_F06_belief_reference.csv", belief_rows)
    write_csv("F09_action_transition.csv", action_rows)
    write_csv("F08_step_features.csv", feature_rows)
    write_csv("F11_ship_domain.csv", domain_rows)
    write_csv("F15_F17_short_risk.csv", risk_rows)
    write_csv("F18_navigation_reward.csv", navigation_rows)
    write_csv("F19_actual_cost.csv", actual_rows)
    write_csv("F20_task_dqn.csv", task_rows)
    write_csv("F21_safety_iqn_target.csv", iqn_rows)
    write_csv("F22_upper_tail_cvar.csv", cvar_rows)
    write_csv("F23_F28_decision_gate.csv", gate_rows)
    write_csv("F29_candidate_compliance.csv", compliance_rows)
    write_csv("phase8_formal_conformance.csv", phase8_rows)
    write_csv("C01_C09_causal_tests.csv", causal_rows)
    formula_summary = {
        "float64_tolerance": {"atol": ATOL64, "rtol": RTOL64},
        "float32_tolerance": {"atol": ATOL32, "rtol": RTOL32},
        "belief": belief_rows,
        "action_transition": action_rows,
        "candidate_features": feature_rows,
        "ship_domain": domain_rows,
        "short_risk": risk_rows,
        "navigation_reward": navigation_rows,
        "actual_cost": actual_rows,
        "task_dqn": task_rows,
        "safety_iqn_target": iqn_rows,
        "upper_tail_cvar": cvar_rows,
        "decision_gate": gate_rows,
        "candidate_compliance": compliance_rows,
    }
    (AUDIT / "formula_test_results.txt").write_text(json.dumps(formula_summary, indent=2, default=str), encoding="utf-8")
    (AUDIT / "integration_test_results.txt").write_text(json.dumps(causal_rows, indent=2, default=str), encoding="utf-8")
    f08_pass = (
        len(feature_rows)
        == 2 * len(cfg["target_vessels"]["vessels"])
        * int(cfg["prediction"]["horizon_steps"])
        and all(bool(row["finite"]) for row in feature_rows)
        and len({(row["action"], row["step"], row["predicted_dcpa"], row["predicted_tcpa"], row["relative_bearing"]) for row in feature_rows}) > 2
    )
    c04_status = next(row["status"] for row in causal_rows if row["test"] == "C04")
    f29_pass = all(
        float(row["absolute_error"]) <= ATOL64 for row in compliance_rows
    )
    c09_status = next(row["status"] for row in causal_rows if row["test"] == "C09")
    f18_pass = all(
        float(row["absolute_error"]) <= ATOL64 for row in navigation_rows
    )
    print(json.dumps({"formula_evidence_files": 13, "phase8": {row["formula"]: row["status"] for row in phase8_rows}, "round2": {"F08": "PASS" if f08_pass else "FAIL", "F09": "PASS" if action_rows[0]["max_abs_error"] <= ATOL32 and c04_status == "PASS" else "FAIL", "C04": c04_status}, "round3": {"F29": "PASS" if f29_pass else "FAIL", "F30": "PASS" if c09_status == "PASS" else "FAIL", "C09": c09_status}, "round4": {"F18": "PASS" if f18_pass else "FAIL"}, "causal": {row["test"]: row["status"] for row in causal_rows}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
