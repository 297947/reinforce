"""Candidate-action COLREGs rule scoring after safety filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from acbr_siqn.colregs.encounter_classifier import EncounterAssessment
from acbr_siqn.colregs.phase_machine import EncounterPhase
from acbr_siqn.colregs.responsibility import OwnshipResponsibility
from acbr_siqn.environment.contracts import ActionSpec


@dataclass(frozen=True)
class RuleContext:
    """Separated classification, responsibility, phase, and compliance inputs."""

    assessment: EncounterAssessment
    responsibility: OwnshipResponsibility
    phase: EncounterPhase
    compliance_probability: float


class ColregsRuleScorer:
    """Score rule violations without adding them to reward or safety cost."""

    def __init__(self, config: dict[str, Any], action_config: dict[str, Any]):
        self.longitudinal_weight = float(config["longitudinal_score_weight"])
        self.noncompliance_deceleration_credit = float(
            config["noncompliance_deceleration_credit"]
        )
        self.give_way_starboard_scale = float(
            config["give_way_starboard_scale"]
        )
        self.give_way_straight_score = float(config["give_way_straight_score"])
        self.give_way_port_scale = float(config["give_way_port_scale"])
        self.maximum_yaw = max(
            abs(float(value))
            for value in action_config["yaw_rate_commands"].values()
        )
        self.maximum_longitudinal = max(
            abs(float(value))
            for value in action_config["longitudinal_commands"].values()
        )

    def _context_score(self, action: ActionSpec, context: RuleContext) -> float:
        if context.phase is EncounterPhase.NO_RISK:
            return 0.0
        yaw_normalized = action.yaw_rate_command / self.maximum_yaw
        longitudinal_normalized = (
            action.longitudinal_command / self.maximum_longitudinal
        )
        if context.phase is EncounterPhase.EMERGENCY:
            return 0.0
        if context.responsibility in {
            OwnshipResponsibility.GIVE_WAY,
            OwnshipResponsibility.MUTUAL,
        } or context.phase is EncounterPhase.TARGET_NON_COMPLIANCE:
            if yaw_normalized < 0.0:
                yaw_score = self.give_way_starboard_scale * (
                    1.0 + yaw_normalized
                )
            elif yaw_normalized == 0.0:
                yaw_score = self.give_way_straight_score
            else:
                yaw_score = (
                    self.give_way_straight_score
                    + self.give_way_port_scale * yaw_normalized
                )
            deceleration_credit = self.noncompliance_deceleration_credit * max(
                0.0, -longitudinal_normalized
            )
            return float(np.clip(yaw_score - deceleration_credit, 0.0, 1.0))

        course_change = abs(yaw_normalized)
        speed_change = abs(longitudinal_normalized)
        stand_on_score = np.clip(
            course_change + self.longitudinal_weight * speed_change,
            0.0,
            1.0,
        )
        if yaw_normalized < 0.0:
            defensive_score = self.give_way_starboard_scale * (
                1.0 + yaw_normalized
            )
        elif yaw_normalized == 0.0:
            defensive_score = self.give_way_straight_score
        else:
            defensive_score = (
                self.give_way_straight_score
                + self.give_way_port_scale * yaw_normalized
            )
        defensive_score = np.clip(
            defensive_score
            - self.noncompliance_deceleration_credit
            * max(0.0, -longitudinal_normalized),
            0.0,
            1.0,
        )
        probability = float(np.clip(context.compliance_probability, 0.0, 1.0))
        return float(
            probability * stand_on_score
            + (1.0 - probability) * defensive_score
        )

    def score_actions(
        self,
        actions: Sequence[ActionSpec],
        contexts: Sequence[RuleContext],
    ) -> np.ndarray:
        """Return one maximum rule-violation score per candidate action."""

        scores = np.asarray(
            [
                max(
                    (self._context_score(action, context) for context in contexts),
                    default=0.0,
                )
                for action in actions
            ],
            dtype=np.float64,
        )
        if not np.isfinite(scores).all() or np.any(scores < 0.0):
            raise FloatingPointError("COLREGs rule scores are invalid")
        return scores

    def score_candidate_contexts(
        self,
        actions: Sequence[ActionSpec],
        contexts_by_action: Sequence[Sequence[RuleContext]],
    ) -> np.ndarray:
        """Score each action with its F29 action-conditioned contexts."""

        if len(actions) != len(contexts_by_action):
            raise ValueError("candidate context count must match action count")
        scores = np.asarray(
            [
                max(
                    (
                        self._context_score(action, context)
                        for context in contexts
                    ),
                    default=0.0,
                )
                for action, contexts in zip(actions, contexts_by_action)
            ],
            dtype=np.float64,
        )
        if not np.isfinite(scores).all() or np.any(scores < 0.0):
            raise FloatingPointError("candidate COLREGs rule scores are invalid")
        return scores
