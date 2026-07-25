"""Phase 5 dual-timescale safety gate and lexicographic action decision."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np
import torch

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
)
from acbr_siqn.colregs import (
    ColregsRuleScorer,
    EncounterClassifier,
    EncounterPhase,
    EncounterPhaseMachine,
    EncounterType,
    RuleContext,
    TargetComplianceEstimator,
    assign_ownship_responsibility,
)
from acbr_siqn.environment.action_space import DiscreteManeuverSpace
from acbr_siqn.environment.contracts import SceneObservation
from acbr_siqn.policy.model import Phase2Policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.risk.short_term_risk import (
    ShortTermRiskEstimate,
    ShortTermRiskEvaluator,
)


@dataclass(frozen=True)
class DecisionGateResult:
    """Auditable safe sets and the final selected candidate action."""

    selected_action: int
    short_term_safe_actions: tuple[int, ...]
    long_term_safe_actions: tuple[int, ...]
    safe_actions: tuple[int, ...]
    rule_eligible_actions: tuple[int, ...]
    used_empty_safe_set_fallback: bool
    emergency_override: bool
    maximum_normalized_violation: tuple[float, ...]


class DualTimescaleDecisionGate:
    """Intersect short/long safe sets, then apply rules and scalar task Q."""

    def __init__(self, config: dict[str, Any]):
        self.short_term_cvar_threshold = float(
            config["short_term_cvar_threshold"]
        )
        self.collision_probability_threshold = float(
            config["collision_probability_threshold"]
        )
        self.long_term_cvar_threshold = float(
            config["long_term_cvar_threshold"]
        )
        self.rule_score_tolerance = float(config["rule_score_tolerance"])
        self.normalized_violation_tolerance = float(
            config["normalized_violation_tolerance"]
        )

    @staticmethod
    def _vector(name: str, values: Sequence[float], count: int) -> np.ndarray:
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (count,) or not np.isfinite(vector).all():
            raise ValueError(f"{name} must be a finite vector of length {count}")
        return vector

    @staticmethod
    def _highest_task_q(candidates: np.ndarray, task_q: np.ndarray) -> int:
        if candidates.size == 0:
            raise ValueError("cannot choose from an empty candidate set")
        values = task_q[candidates]
        maximum = float(values.max())
        return int(candidates[np.flatnonzero(values == maximum)[0]])

    def select(
        self,
        short_term_cvar: Sequence[float],
        collision_probability: Sequence[float],
        long_term_cvar: Sequence[float],
        colregs_scores: Sequence[float],
        task_q_values: Sequence[float],
        emergency: bool = False,
    ) -> DecisionGateResult:
        """Select without ever adding short- and long-timescale risks."""

        count = len(task_q_values)
        if count <= 0:
            raise ValueError("at least one candidate action is required")
        short = self._vector("short_term_cvar", short_term_cvar, count)
        collision = self._vector(
            "collision_probability", collision_probability, count
        )
        long = self._vector("long_term_cvar", long_term_cvar, count)
        rules = self._vector("colregs_scores", colregs_scores, count)
        task_q = self._vector("task_q_values", task_q_values, count)
        if np.any(short < 0.0) or np.any(collision < 0.0) or np.any(collision > 1.0):
            raise ValueError("short risk and collision probabilities are invalid")

        short_mask = (short <= self.short_term_cvar_threshold) & (
            collision <= self.collision_probability_threshold
        )
        long_mask = long <= self.long_term_cvar_threshold
        safe_mask = short_mask & long_mask
        short_actions = np.flatnonzero(short_mask)
        long_actions = np.flatnonzero(long_mask)
        safe_actions = np.flatnonzero(safe_mask)
        normalized = np.maximum.reduce(
            (
                short / self.short_term_cvar_threshold,
                collision / self.collision_probability_threshold,
                long / self.long_term_cvar_threshold,
            )
        )

        fallback = safe_actions.size == 0
        rule_eligible = np.empty(0, dtype=np.int64)
        if fallback:
            minimum = float(normalized.min())
            safest = np.flatnonzero(
                normalized <= minimum + self.normalized_violation_tolerance
            )
            selected = self._highest_task_q(safest, task_q)
        elif emergency:
            safe_normalized = normalized[safe_actions]
            minimum = float(safe_normalized.min())
            safest = safe_actions[
                safe_normalized
                <= minimum + self.normalized_violation_tolerance
            ]
            selected = self._highest_task_q(safest, task_q)
        else:
            minimum_rule_score = float(rules[safe_actions].min())
            rule_eligible = safe_actions[
                rules[safe_actions]
                <= minimum_rule_score + self.rule_score_tolerance
            ]
            selected = self._highest_task_q(rule_eligible, task_q)

        return DecisionGateResult(
            selected_action=selected,
            short_term_safe_actions=tuple(int(item) for item in short_actions),
            long_term_safe_actions=tuple(int(item) for item in long_actions),
            safe_actions=tuple(int(item) for item in safe_actions),
            rule_eligible_actions=tuple(int(item) for item in rule_eligible),
            used_empty_safe_set_fallback=fallback,
            emergency_override=bool(emergency),
            maximum_normalized_violation=tuple(float(item) for item in normalized),
        )


@dataclass(frozen=True)
class Phase5Decision:
    """Full Phase 5 diagnostic decision without mutating the environment."""

    gate: DecisionGateResult
    short_term_risk: tuple[ShortTermRiskEstimate, ...]
    long_term_cvar: tuple[float, ...]
    task_q_values: tuple[float, ...]
    colregs_scores: tuple[float, ...]
    rule_contexts: tuple[RuleContext, ...]
    candidate_rule_contexts: tuple[tuple[RuleContext, ...], ...]
    emergency: bool


class Phase5DecisionCoordinator:
    """Combine Phase 2 values, Phase 4 risk, and separated COLREGs processing."""

    def __init__(
        self,
        config: dict[str, Any],
        policy: Phase2Policy,
        tensorizer: SceneTensorizer,
        device: str | torch.device = "cpu",
        action_conditioned_model: ActionConditionedTransitionResidual | None = None,
        diagnostics_level: int = 0,
    ):
        self.config = config
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.policy.eval()
        self.tensorizer = tensorizer
        self.diagnostics_level = int(diagnostics_level)
        self.action_space = DiscreteManeuverSpace(config["action_space"])
        self.short_term_evaluator = ShortTermRiskEvaluator(
            config, action_conditioned_model=action_conditioned_model
        )
        self.gate = DualTimescaleDecisionGate(config["safety_gate"])
        self.classifier = EncounterClassifier(config["colregs"])
        self.compliance_estimator = TargetComplianceEstimator(config["colregs"])
        self.phase_machine = EncounterPhaseMachine(config["colregs"])
        self.rule_scorer = ColregsRuleScorer(
            config["colregs"], config["action_space"]
        )
        self.long_term_beta = float(config["safety_iqn"]["upper_tail_beta"])
        self.long_term_num_tau = int(
            config["safety_iqn"]["evaluation_num_tau"]
        )
        self.emergency_distance = float(config["colregs"]["emergency_distance"])
        self.emergency_collision_probability = float(
            config["colregs"]["emergency_collision_probability"]
        )

    def reset(self) -> None:
        """Reset stateful encounter phases between episodes."""

        self.phase_machine.reset()

    def _rule_contexts(
        self, observation: SceneObservation, emergency: bool
    ) -> tuple[RuleContext, ...]:
        encounter_by_id = {
            encounter.target_id: encounter for encounter in observation.encounters
        }
        history_by_id = {
            history.target_id: history for history in observation.target_history
        }
        contexts: list[RuleContext] = []
        for target in observation.targets:
            encounter = encounter_by_id[target.target_id]
            assessment = self.classifier.classify(
                target.target_id,
                target.relative_position,
                target.heading_difference,
                encounter.dcpa,
                encounter.tcpa,
            )
            responsibility = assign_ownship_responsibility(
                assessment.encounter_type
            )
            history = history_by_id[target.target_id]
            compliance = self.compliance_estimator.estimate(
                target.target_id, history.states, responsibility
            )
            phase = self.phase_machine.update(
                assessment,
                responsibility,
                compliance,
                emergency=emergency,
            )
            contexts.append(
                RuleContext(
                    assessment=assessment,
                    responsibility=responsibility,
                    phase=phase,
                    compliance_probability=compliance.probability,
                )
            )
        return tuple(contexts)

    def decide(
        self,
        observation: SceneObservation,
        seed: int | None = None,
        current_longitudinal_command: float = 0.0,
        current_yaw_rate_command: float = 0.0,
    ) -> Phase5Decision:
        """Run one finite CPU decision while preserving all diagnostic signals."""

        inputs = self.tensorizer.batch([observation], self.device)
        generator = torch.Generator().manual_seed(
            int(self.config["training"]["seed"] if seed is None else seed)
        )
        with torch.no_grad():
            embedding = self.policy.encode(inputs)
            task_q = self.policy.task_head(embedding).squeeze(0)
            long_term, _ = self.policy.safety_head.upper_tail_cvar(
                embedding,
                beta=self.long_term_beta,
                num_tau=self.long_term_num_tau,
                generator=generator,
            )
            long_term = long_term.squeeze(0)
        current_emergency = any(
            target.distance <= self.emergency_distance
            for target in observation.targets
        )
        contexts = self._rule_contexts(observation, current_emergency)
        phase_overrides = {
            context.assessment.target_id: context.phase for context in contexts
        }
        compliance_contexts = {
            context.assessment.target_id: (
                context.responsibility,
                context.phase,
            )
            for context in contexts
        }
        short_term = self.short_term_evaluator.evaluate_all(
            observation,
            seed=seed,
            current_longitudinal_command=current_longitudinal_command,
            current_yaw_rate_command=current_yaw_rate_command,
            phase_overrides=phase_overrides,
            compliance_contexts=compliance_contexts,
            diagnostics_level=self.diagnostics_level,
        )
        collision_probabilities = np.asarray(
            [item.predicted_collision_probability for item in short_term]
        )
        unavoidable_predicted_collision = bool(
            collision_probabilities.min(initial=1.0)
            >= self.emergency_collision_probability
        )
        emergency = current_emergency or unavoidable_predicted_collision
        if emergency and not current_emergency:
            contexts = tuple(
                replace(context, phase=EncounterPhase.EMERGENCY)
                if context.assessment.encounter_type is not EncounterType.CLEAR
                else context
                for context in contexts
            )
        candidate_contexts: list[tuple[RuleContext, ...]] = []
        for estimate in short_term:
            compliance_by_target = {
                item.target_id: item.probability
                for item in estimate.candidate_compliance
            }
            candidate_contexts.append(
                tuple(
                    replace(
                        context,
                        compliance_probability=compliance_by_target.get(
                            context.assessment.target_id,
                            context.compliance_probability,
                        ),
                    )
                    for context in contexts
                )
            )
        candidate_rule_contexts = tuple(candidate_contexts)
        colregs_scores = self.rule_scorer.score_candidate_contexts(
            self.action_space.actions, candidate_rule_contexts
        )
        gate = self.gate.select(
            short_term_cvar=[item.upper_tail_cvar for item in short_term],
            collision_probability=collision_probabilities,
            long_term_cvar=long_term.cpu().numpy(),
            colregs_scores=colregs_scores,
            task_q_values=task_q.cpu().numpy(),
            emergency=emergency,
        )
        return Phase5Decision(
            gate=gate,
            short_term_risk=short_term,
            long_term_cvar=tuple(float(item) for item in long_term.cpu().numpy()),
            task_q_values=tuple(float(item) for item in task_q.cpu().numpy()),
            colregs_scores=tuple(float(item) for item in colregs_scores),
            rule_contexts=contexts,
            candidate_rule_contexts=candidate_rule_contexts,
            emergency=emergency,
        )
