"""End-to-end CPU Phase 5 task/safety/rule decision integration."""

from __future__ import annotations

import numpy as np

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.policy.decision_gate import Phase5DecisionCoordinator
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.seeding import seed_everything
from tests.conftest import PHASE5_CONFIG


def test_phase5_coordinator_returns_finite_auditable_decision_on_cpu() -> None:
    config = load_config(PHASE5_CONFIG)
    seed_everything(53)
    env = ACBREnv(config, seed=53)
    observation, _ = env.reset(seed=53)
    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    coordinator = Phase5DecisionCoordinator(config, policy, tensorizer)
    decision = coordinator.decide(observation, seed=53)
    assert 0 <= decision.gate.selected_action < 15
    assert len(decision.short_term_risk) == 15
    assert np.isfinite(decision.long_term_cvar).all()
    assert np.isfinite(decision.task_q_values).all()
    assert np.isfinite(decision.colregs_scores).all()
    assert len(decision.candidate_rule_contexts) == 15
    assert all(
        len(estimate.candidate_compliance) == len(observation.targets)
        for estimate in decision.short_term_risk
    )
    for estimate, contexts in zip(
        decision.short_term_risk, decision.candidate_rule_contexts
    ):
        by_target = {
            item.target_id: item.probability
            for item in estimate.candidate_compliance
        }
        assert all(
            context.compliance_probability
            == by_target[context.assessment.target_id]
            for context in contexts
        )
    expected_intersection = tuple(
        sorted(
            set(decision.gate.short_term_safe_actions).intersection(
                decision.gate.long_term_safe_actions
            )
        )
    )
    assert decision.gate.safe_actions == expected_intersection
    if decision.gate.safe_actions:
        assert decision.gate.selected_action in decision.gate.safe_actions
    else:
        assert decision.gate.used_empty_safe_set_fallback
    result = env.step(decision.gate.selected_action)
    assert np.isfinite(result.navigation_reward)
    assert np.isfinite(result.actual_safety_cost)
