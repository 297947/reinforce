"""COLREGs rule scoring is separate and phase/responsibility aware."""

from __future__ import annotations

from acbr_siqn.colregs.encounter_classifier import (
    EncounterAssessment,
    EncounterType,
)
from acbr_siqn.colregs.phase_machine import EncounterPhase
from acbr_siqn.colregs.responsibility import OwnshipResponsibility
from acbr_siqn.colregs.rule_score import ColregsRuleScorer, RuleContext
from acbr_siqn.environment.action_space import DiscreteManeuverSpace
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE5_CONFIG


def _context(responsibility: OwnshipResponsibility) -> RuleContext:
    return RuleContext(
        EncounterAssessment("t", EncounterType.HEAD_ON, 0.0, 1.0, 5.0),
        responsibility,
        EncounterPhase.NORMAL_MANEUVER,
        compliance_probability=1.0,
    )


def test_give_way_rule_prefers_starboard_over_port() -> None:
    config = load_config(PHASE5_CONFIG)
    actions = DiscreteManeuverSpace(config["action_space"])
    scores = ColregsRuleScorer(
        config["colregs"], config["action_space"]
    ).score_actions(actions.actions, [_context(OwnshipResponsibility.GIVE_WAY)])
    assert scores[4] < scores[0]


def test_stand_on_rule_prefers_maintain_straight() -> None:
    config = load_config(PHASE5_CONFIG)
    actions = DiscreteManeuverSpace(config["action_space"])
    scores = ColregsRuleScorer(
        config["colregs"], config["action_space"]
    ).score_actions(actions.actions, [_context(OwnshipResponsibility.STAND_ON)])
    assert scores[actions.neutral_index] == 0.0
    assert scores[actions.neutral_index] < scores[5]


def test_f29_candidate_compliance_changes_candidate_rule_ranking() -> None:
    config = load_config(PHASE5_CONFIG)
    actions = DiscreteManeuverSpace(config["action_space"])
    scorer = ColregsRuleScorer(config["colregs"], config["action_space"])
    compliant = _context(OwnshipResponsibility.STAND_ON)
    noncompliant = RuleContext(
        compliant.assessment,
        compliant.responsibility,
        compliant.phase,
        compliance_probability=0.0,
    )
    contexts_by_action = tuple((noncompliant,) for _ in actions.actions)

    scores = scorer.score_candidate_contexts(actions.actions, contexts_by_action)

    assert scores[actions.neutral_index] > scores[4]
