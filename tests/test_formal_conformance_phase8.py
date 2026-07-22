"""Formula-level regression tests for Phase 8 formal conformance remediation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.environment.contracts import ActionDecision
from acbr_siqn.environment.observation_builder import closest_point_of_approach
from acbr_siqn.environment.target_behaviors import create_target_behavior
from acbr_siqn.policy.safety_iqn import quantile_huber_loss
from acbr_siqn.risk.candidate_rollout import OwnshipTrajectory
from acbr_siqn.risk.ship_domain import AsymmetricShipDomain
from acbr_siqn.risk.short_term_risk import ShortTermRiskEvaluator
from acbr_siqn.risk.target_sampler import TargetTrajectorySamples
from acbr_siqn.training.replay_buffer import ReplayBuffer, Transition
from acbr_siqn.training.trainer import Phase2Trainer
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE4_CONFIG


def test_f18_navigation_smoothness_uses_squared_normalized_physical_commands() -> None:
    config = load_config(PHASE4_CONFIG)
    env = ACBREnv(config, seed=43)
    env.reset(seed=43)
    maximum_longitudinal = max(
        abs(float(value))
        for value in config["action_space"]["longitudinal_commands"].values()
    )
    maximum_yaw = max(
        abs(float(value))
        for value in config["action_space"]["yaw_rate_commands"].values()
    )
    decision = ActionDecision(
        requested_index=0,
        selected_index=0,
        applied_longitudinal_command=0.5 * maximum_longitudinal,
        applied_yaw_rate_command=-0.5 * maximum_yaw,
        previous_longitudinal_command=0.0,
        previous_yaw_rate_command=0.0,
        switched=True,
        held=False,
        emergency_interruption=False,
    )

    breakdown = env._navigation_breakdown(
        distance_before=env.ownship.distance_to_goal(),
        decision=decision,
        reached_goal=False,
    )

    expected_severity = 0.5**2 + (-0.5) ** 2
    assert breakdown.action_smoothness == pytest.approx(
        -float(config["reward"]["action_smoothness_scale"])
        * expected_severity
    )


def _risk_fixture() -> tuple[
    dict[str, object],
    ShortTermRiskEvaluator,
    OwnshipTrajectory,
    TargetTrajectorySamples,
]:
    config = load_config(PHASE4_CONFIG)
    evaluator = ShortTermRiskEvaluator(config)
    sample_count = int(config["prediction"]["trajectory_samples"])
    horizon_steps = int(config["prediction"]["horizon_steps"])
    fore = float(config["ship_domain"]["fore"])
    own_positions = np.repeat(
        np.asarray([[[0.5 * fore, 0.0]]], dtype=np.float64),
        horizon_steps,
        axis=1,
    )[0]
    ownship = OwnshipTrajectory(
        action_index=0,
        positions=own_positions,
        headings=np.zeros(horizon_steps, dtype=np.float64),
        speeds=np.zeros(horizon_steps, dtype=np.float64),
        velocities=np.zeros((horizon_steps, 2), dtype=np.float64),
    )
    target = TargetTrajectorySamples(
        target_id="formula-target",
        mode_indices=np.zeros((sample_count, horizon_steps), dtype=np.int64),
        positions=np.zeros((sample_count, horizon_steps, 2), dtype=np.float64),
        headings=np.zeros((sample_count, horizon_steps), dtype=np.float64),
        speeds=np.zeros((sample_count, horizon_steps), dtype=np.float64),
        collision_radius=0.2,
    )
    return config, evaluator, ownship, target


def test_f11_four_physical_quadrants_map_to_formal_radii() -> None:
    """Ahead/aft/physical-port/physical-starboard select the named radii."""

    domain = AsymmetricShipDomain(fore=8.0, aft=4.0, port=6.0, starboard=2.0)
    target = np.zeros(2, dtype=np.float64)

    # The simulator uses a conventional CCW world frame: at heading zero,
    # physical port is +world-y and physical starboard is -world-y.  F11's
    # formal local transverse coordinate instead defines starboard as positive.
    assert np.allclose(
        domain.formal_local_coordinates(np.array([4.0, 0.0]), target, 0.0),
        np.array([4.0, 0.0]),
    )
    assert np.allclose(
        domain.formal_local_coordinates(np.array([-2.0, 0.0]), target, 0.0),
        np.array([-2.0, 0.0]),
    )
    assert np.allclose(
        domain.formal_local_coordinates(np.array([0.0, 3.0]), target, 0.0),
        np.array([0.0, -3.0]),
    )
    assert np.allclose(
        domain.formal_local_coordinates(np.array([0.0, -1.0]), target, 0.0),
        np.array([0.0, 1.0]),
    )
    for point in (
        np.array([4.0, 0.0]),
        np.array([-2.0, 0.0]),
        np.array([0.0, 3.0]),
        np.array([0.0, -1.0]),
    ):
        assert domain.intrusion_severity(point, target, 0.0) == pytest.approx(0.5)


def test_f12_single_target_dynamic_risk_uses_squared_domain_intrusion() -> None:
    config, evaluator, ownship, target = _risk_fixture()
    cost, collision = evaluator._target_costs(ownship, target)
    expected = float(config["short_term_risk"]["domain_intrusion_cost"]) * 0.5**2
    assert not collision.any()
    assert np.allclose(cost, expected)


def test_f13_default_multi_target_aggregation_is_stable_logsumexp() -> None:
    config, evaluator, _, _ = _risk_fixture()
    assert config["short_term_risk"]["multi_vessel_aggregation"] == "logsumexp"
    eta = 3.5
    config["short_term_risk"]["multi_vessel_aggregation"] = "logsumexp"
    config["short_term_risk"]["logsumexp_eta"] = eta
    evaluator = ShortTermRiskEvaluator(config)
    costs = np.array(
        [
            [[1000.0, 1001.0], [999.0, 998.0]],
            [[1000.5, 999.0], [1002.0, 1000.0]],
            [[998.0, 1000.0], [1000.0, 1001.0]],
        ],
        dtype=np.float64,
    )
    scaled = eta * costs
    maximum = scaled.max(axis=0)
    expected = (maximum + np.log(np.exp(scaled - maximum).sum(axis=0))) / eta
    assert np.allclose(evaluator._aggregate_target_costs(costs), expected)
    assert np.isfinite(evaluator._aggregate_target_costs(costs)).all()


def test_f14_static_obstacle_risk_is_squared_and_zero_outside() -> None:
    config, evaluator, ownship, _ = _risk_fixture()
    obstacle_radius = 0.1
    hull_radii = evaluator.ownship_radius + obstacle_radius
    half_safe_clearance_center_distance = (
        hull_radii + 0.5 * evaluator.static_safety_distance
    )
    positions = np.repeat(
        np.asarray([[half_safe_clearance_center_distance, 0.0]], dtype=np.float64),
        evaluator.horizon_steps,
        axis=0,
    )
    ownship = OwnshipTrajectory(
        action_index=ownship.action_index,
        positions=positions,
        headings=ownship.headings,
        speeds=ownship.speeds,
        velocities=ownship.velocities,
    )
    cost, collision = evaluator._static_costs(
        ownship, ((np.zeros(2, dtype=np.float64), obstacle_radius),)
    )
    expected = float(config["short_term_risk"]["static_obstacle_cost"]) * 0.5**2
    assert not collision.any()
    assert np.allclose(cost, expected)

    outside = OwnshipTrajectory(
        action_index=ownship.action_index,
        positions=np.repeat(
            np.asarray(
                [[hull_radii + evaluator.static_safety_distance + 1.0e-6, 0.0]]
            ),
            evaluator.horizon_steps,
            axis=0,
        ),
        headings=ownship.headings,
        speeds=ownship.speeds,
        velocities=ownship.velocities,
    )
    outside_cost, _ = evaluator._static_costs(
        outside, ((np.zeros(2, dtype=np.float64), obstacle_radius),)
    )
    assert np.array_equal(outside_cost, np.zeros(evaluator.horizon_steps))


def test_f19_actual_step_cost_uses_post_transition_asymmetric_squared_terms(
    tmp_path,
) -> None:
    config = load_config(PHASE4_CONFIG)
    env = ACBREnv(config, seed=43)
    env.reset(seed=43)
    env.current = np.zeros(2, dtype=np.float64)
    env.ownship.speed = 0.0
    primary = env.targets[0]
    primary.x = env.ownship.x - 0.5 * float(config["ship_domain"]["fore"])
    primary.y = env.ownship.y
    primary.heading = 0.0
    primary.speed = 0.0
    primary.behavior = create_target_behavior(
        "CV", primary.max_acceleration, primary.max_yaw_rate, {}
    )
    for index, other in enumerate(env.targets[1:], start=1):
        other.x = env.ownship.x + 100.0 + index
        other.y = env.ownship.y + 100.0 + index
        other.speed = 0.0
        other.behavior = create_target_behavior(
            "CV", other.max_acceleration, other.max_yaw_rate, {}
        )
    result = env.step(env.action_space.neutral_index)

    collision = env._collision_indicator()
    minimum_domain_distance = np.inf
    maximum_cpa_severity = 0.0
    own_velocity = env.ownship.ground_velocity(env.current)
    horizon = float(config["short_term_risk"]["cpa_horizon_seconds"])
    dcpa_safe = float(config["short_term_risk"]["dangerous_dcpa"])
    radii = config["ship_domain"]
    for target in env.targets:
        relative = env.ownship.position - target.position
        cosine = np.cos(target.heading)
        sine = np.sin(target.heading)
        longitudinal = cosine * relative[0] + sine * relative[1]
        port_positive = -sine * relative[0] + cosine * relative[1]
        starboard_positive = -port_positive
        radius_x = float(radii["fore"] if longitudinal >= 0.0 else radii["aft"])
        radius_y = float(
            radii["starboard"] if starboard_positive >= 0.0 else radii["port"]
        )
        distance = np.sqrt(
            (longitudinal / radius_x) ** 2
            + (starboard_positive / radius_y) ** 2
        )
        minimum_domain_distance = min(minimum_domain_distance, float(distance))

        relative_position = target.position - env.ownship.position
        relative_velocity = target.ground_velocity(env.current) - own_velocity
        dcpa, tcpa = closest_point_of_approach(
            relative_position, relative_velocity, horizon
        )
        if 0.0 < tcpa < horizon:
            maximum_cpa_severity = max(
                maximum_cpa_severity,
                max(1.0 - dcpa / dcpa_safe, 0.0) ** 2,
            )

    if not env.targets:
        minimum_domain_distance = 1.0
    weights = config["safety_cost"]
    expected = (
        float(weights["collision"]) * collision
        + float(weights["ship_domain_intrusion"])
        * max(1.0 - minimum_domain_distance, 0.0) ** 2
        + float(weights["dangerous_cpa"]) * maximum_cpa_severity
    )
    assert result.actual_safety_cost == pytest.approx(expected)

    original = env._safety_breakdown().total
    env.config["prediction"]["horizon_steps"] = 2
    env.config["prediction"]["trajectory_samples"] = 3
    env.config["short_term_risk"]["upper_tail_beta"] = 0.5
    assert env._safety_breakdown().total == pytest.approx(original)

    transition = Transition(
        observation=result.observation,
        action=env.action_space.neutral_index,
        navigation_reward=result.navigation_reward,
        actual_safety_cost=result.actual_safety_cost,
        next_observation=result.observation,
        terminated=result.terminated,
        truncated=result.truncated,
    )
    replay = ReplayBuffer(capacity=1, batch_size=1, seed=43)
    replay.add(transition)
    replay_path = tmp_path / "phase8_actual_cost_replay.pkl"
    replay.save(replay_path)
    stored = ReplayBuffer.load(replay_path).sample(1)[0]
    assert stored.actual_safety_cost == result.actual_safety_cost
    assert stored.safety_cost_source == "environment_actual"
    immediate = Phase2Trainer.immediate_safety_costs([stored])
    assert float(immediate.item()) == pytest.approx(result.actual_safety_cost)


def test_f21_quantile_huber_averages_both_quantile_dimensions() -> None:
    predicted = torch.tensor(
        [[[0.2], [1.1], [1.7]], [[-0.3], [0.4], [2.2]]],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [
            [[0.0], [0.8], [1.5], [3.0]],
            [[-0.1], [0.2], [1.4], [2.8]],
        ],
        dtype=torch.float32,
    )
    fractions = torch.tensor(
        [[[0.1], [0.5], [0.9]], [[0.2], [0.6], [0.95]]],
        dtype=torch.float32,
    )
    production = quantile_huber_loss(predicted, targets, fractions, kappa=1.0)
    assert float(production) == pytest.approx(0.2054166663, abs=1.0e-7)
