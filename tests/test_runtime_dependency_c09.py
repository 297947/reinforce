"""C09 controlled interventions on the production runtime decision chain."""

from __future__ import annotations

import copy
import math
from unittest.mock import patch

import numpy as np
import torch

from acbr_siqn.belief.future_mode_predictor import ModeSequenceSamples
from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverBelief, ManeuverMode
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.environment.contracts import (
    EncounterObservation,
    SceneObservation,
    TargetHistory,
    TargetObservation,
)
from acbr_siqn.policy.decision_gate import (
    DualTimescaleDecisionGate,
    Phase5DecisionCoordinator,
)
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.risk.short_term_risk import (
    ShortTermRiskEstimate,
    ShortTermRiskEvaluator,
)
from acbr_siqn.risk.target_sampler import TargetTrajectorySamples
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE5_CONFIG


def _head_on_scene(mode: ManeuverMode) -> SceneObservation:
    probabilities = {item: 0.0 for item in ALL_MODES}
    probabilities[mode] = 1.0
    state = (5.0, 0.0, math.pi, 1.0, -1.0, 0.0)
    belief = ManeuverBelief(
        target_id="target_0",
        mode_probabilities=probabilities,
        unknown_probability=probabilities[ManeuverMode.UNKNOWN],
        switch_probability=0.0,
        mode_entropy=0.0,
        state_mean=(5.0, 0.0, -1.0, 0.0),
        state_covariance=tuple(tuple(row) for row in np.eye(4) * 1.0e-8),
        mode_duration=3,
    )
    return SceneObservation(
        ownship=(0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
        goal_relative=(30.0, 0.0, 30.0, 0.0),
        current_disturbance=(0.0, 0.0),
        static_obstacles=(),
        targets=(
            TargetObservation(
                "target_0", (5.0, 0.0), (-2.0, 0.0), 5.0, 0.0, math.pi, 1.0
            ),
        ),
        target_history=(TargetHistory("target_0", (state,)),),
        encounters=(EncounterObservation("target_0", "HEAD_ON", 0.0, 2.5),),
        belief_summaries=(belief,),
    )


def _gate_action(config: dict, estimates: tuple[ShortTermRiskEstimate, ...]) -> int:
    task_q = np.zeros(15)
    task_q[0] = 100.0
    task_q[14] = 10.0
    return DualTimescaleDecisionGate(config["safety_gate"]).select(
        [item.upper_tail_cvar for item in estimates],
        [item.predicted_collision_probability for item in estimates],
        np.zeros(15),
        np.zeros(15),
        task_q,
    ).selected_action


def test_c09_belief_and_future_transition_change_final_action() -> None:
    config = load_config(PHASE5_CONFIG)
    config = copy.deepcopy(config)
    config["prediction"]["trajectory_samples"] = 256
    evaluator = ShortTermRiskEvaluator(config)
    cv_scene = _head_on_scene(ManeuverMode.CV)
    right_scene = _head_on_scene(ManeuverMode.CT_RIGHT)

    cv_estimates = evaluator.evaluate_all(cv_scene, seed=1)
    right_estimates = evaluator.evaluate_all(right_scene, seed=1)
    assert _gate_action(config, cv_estimates) != _gate_action(config, right_estimates)

    def fixed_sequences(mode: ManeuverMode):
        index = ALL_MODES.index(mode)

        def sample(_belief, sample_count, horizon_steps, **_kwargs):
            return ModeSequenceSamples(
                np.full((sample_count, horizon_steps), index, dtype=np.int64)
            )

        return sample

    with patch.object(
        evaluator.target_sampler.mode_predictor,
        "sample_sequences",
        side_effect=fixed_sequences(ManeuverMode.CV),
    ):
        cv_transition = evaluator.evaluate_all(cv_scene, seed=2)
    with patch.object(
        evaluator.target_sampler.mode_predictor,
        "sample_sequences",
        side_effect=fixed_sequences(ManeuverMode.CT_RIGHT),
    ):
        right_transition = evaluator.evaluate_all(cv_scene, seed=2)
    assert _gate_action(config, cv_transition) != _gate_action(
        config, right_transition
    )


def test_c09_trajectory_sampler_change_reaches_final_action() -> None:
    config = load_config(PHASE5_CONFIG)
    config = copy.deepcopy(config)
    config["prediction"]["trajectory_samples"] = 64
    evaluator = ShortTermRiskEvaluator(config)
    scene = _head_on_scene(ManeuverMode.CV)
    action_zero = evaluator.ownship_rollout.rollout_all(scene)[0]
    sample_count = evaluator.sample_count
    horizon = evaluator.horizon_steps

    def estimates_for(positions: np.ndarray) -> tuple[ShortTermRiskEstimate, ...]:
        target = TargetTrajectorySamples(
            "target_0",
            np.zeros((sample_count, horizon), dtype=np.int64),
            positions,
            np.zeros((sample_count, horizon)),
            np.ones((sample_count, horizon)),
            0.8,
        )

        def sampled(*_args, **kwargs):
            return {"target_0": target}, kwargs.get("random_numbers")

        with patch.object(evaluator.target_sampler, "sample_all", side_effect=sampled):
            return evaluator.evaluate_all(scene, seed=3)

    safe = estimates_for(np.full((sample_count, horizon, 2), 100.0))
    colliding = estimates_for(
        np.broadcast_to(
            action_zero.positions, (sample_count, horizon, 2)
        ).copy()
    )
    assert _gate_action(config, safe) != _gate_action(config, colliding)


def test_c09_short_long_and_colregs_outputs_change_coordinator_action() -> None:
    config = load_config(PHASE5_CONFIG)
    env = ACBREnv(config, seed=53)
    observation, _ = env.reset(seed=53)
    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    coordinator = Phase5DecisionCoordinator(config, policy, tensorizer)

    def short_values(block_action_zero: bool):
        return tuple(
            ShortTermRiskEstimate(
                action_index=index,
                cost_samples=np.array([99.0 if block_action_zero and index == 0 else 0.0]),
                upper_tail_cvar=99.0 if block_action_zero and index == 0 else 0.0,
                predicted_collision_probability=(
                    1.0 if block_action_zero and index == 0 else 0.0
                ),
            )
            for index in range(15)
        )

    task_q = torch.zeros((1, 15))
    task_q[0, 0] = 100.0
    task_q[0, 1] = 10.0

    def decide(short_block=False, long_block=False, rule_block=False):
        long_values = torch.zeros((1, 15))
        if long_block:
            long_values[0, 0] = 99.0
        rule_values = np.zeros(15)
        if rule_block:
            rule_values[0] = 1.0
        with (
            patch.object(policy.task_head, "forward", return_value=task_q),
            patch.object(
                policy.safety_head,
                "upper_tail_cvar",
                return_value=(long_values, torch.zeros((1, 1))),
            ),
            patch.object(
                coordinator.short_term_evaluator,
                "evaluate_all",
                return_value=short_values(short_block),
            ),
            patch.object(
                coordinator.rule_scorer,
                "score_candidate_contexts",
                return_value=rule_values,
            ),
        ):
            return coordinator.decide(observation, seed=53).gate.selected_action

    baseline = decide()
    assert baseline == 0
    assert decide(short_block=True) != baseline
    assert decide(long_block=True) != baseline
    assert decide(rule_block=True) != baseline
