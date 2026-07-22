"""Dual safe-set intersection and lexicographic decision tests."""

from __future__ import annotations

from acbr_siqn.policy.decision_gate import DualTimescaleDecisionGate
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE5_CONFIG


def _gate() -> DualTimescaleDecisionGate:
    return DualTimescaleDecisionGate(load_config(PHASE5_CONFIG)["safety_gate"])


def test_final_safe_set_is_exact_short_long_intersection() -> None:
    result = _gate().select(
        short_term_cvar=[1.0, 1.0, 1.0, 3.0],
        collision_probability=[0.1, 0.1, 0.1, 0.1],
        long_term_cvar=[2.0, 0.5, 0.5, 0.5],
        colregs_scores=[0.0, 0.4, 0.1, 0.0],
        task_q_values=[100.0, 10.0, 1.0, 1000.0],
    )
    assert result.short_term_safe_actions == (0, 1, 2)
    assert result.long_term_safe_actions == (1, 2, 3)
    assert result.safe_actions == (1, 2)
    assert result.selected_action == 2


def test_unsafe_action_cannot_win_with_high_task_q() -> None:
    result = _gate().select(
        short_term_cvar=[3.0, 1.0],
        collision_probability=[0.1, 0.1],
        long_term_cvar=[0.5, 0.5],
        colregs_scores=[0.0, 0.0],
        task_q_values=[10000.0, 0.0],
    )
    assert result.safe_actions == (1,)
    assert result.selected_action == 1


def test_colregs_ranking_only_selects_inside_safe_set() -> None:
    result = _gate().select(
        short_term_cvar=[3.0, 1.0, 1.0],
        collision_probability=[0.1, 0.1, 0.1],
        long_term_cvar=[0.5, 0.5, 0.5],
        colregs_scores=[0.0, 0.8, 0.2],
        task_q_values=[999.0, 100.0, 0.0],
    )
    assert result.rule_eligible_actions == (2,)
    assert result.selected_action == 2


def test_empty_safe_set_selects_minimum_maximum_normalized_violation() -> None:
    result = _gate().select(
        short_term_cvar=[3.0, 2.0, 4.0],
        collision_probability=[0.1, 0.1, 0.1],
        long_term_cvar=[0.5, 2.0, 0.5],
        colregs_scores=[1.0, 0.0, 0.0],
        task_q_values=[0.0, 100.0, 1000.0],
    )
    assert result.safe_actions == ()
    assert result.used_empty_safe_set_fallback is True
    assert result.selected_action == 0


def test_emergency_safety_overrides_normal_colregs_preference() -> None:
    arguments = dict(
        short_term_cvar=[1.8, 0.5],
        collision_probability=[0.2, 0.05],
        long_term_cvar=[0.9, 0.4],
        colregs_scores=[0.0, 1.0],
        task_q_values=[10.0, 0.0],
    )
    normal = _gate().select(**arguments, emergency=False)
    emergency = _gate().select(**arguments, emergency=True)
    assert normal.selected_action == 0
    assert emergency.selected_action == 1
    assert emergency.emergency_override is True
