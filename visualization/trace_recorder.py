"""Read-only adapters from formal ACBR-SIQN outputs to :mod:`trace_schema`."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Mapping
import time

from .trace_schema import EpisodeTrace, NOT_AVAILABLE, StepTrace
from .trace_callback import TraceStepPayload


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


class TraceRecorder:
    """Record explicit inputs/outputs without touching simulation state."""

    def __init__(self, seed: int, *, scenario_id: str = NOT_AVAILABLE,
                 behavior_family: str = NOT_AVAILABLE, episode_id: str = NOT_AVAILABLE,
                 oracle: bool = False, metadata: Mapping[str, Any] | None = None):
        self.trace = EpisodeTrace(
            seed=int(seed), scenario_id=scenario_id, behavior_family=behavior_family,
            episode_id=episode_id, oracle=bool(oracle), metadata=dict(metadata or {}),
        )

    def record_step(self, *, episode_step: int, observation: Any,
                    decision: Any = None, result: Any = None,
                    prediction: Any = None, ground_truth: Any = None,
                    timestamp: float | None = None) -> StepTrace:
        """Capture one already-computed decision snapshot.

        ``ground_truth`` is accepted only for explicitly oracle-tagged traces;
        normal traces store ``not_available`` and cannot leak simulator truth.
        """
        ownship = {"state": _plain(getattr(observation, "ownship", NOT_AVAILABLE)),
                   "goal_relative": _plain(getattr(observation, "goal_relative", NOT_AVAILABLE))}
        targets = []
        for target in getattr(observation, "targets", ()):
            targets.append(_plain(target))
        histories = tuple(_plain(item) for item in getattr(observation, "target_history", ()))
        obstacles = tuple(_plain(item) for item in getattr(observation, "static_obstacles", ()))
        action: Any = NOT_AVAILABLE
        risk: Any = NOT_AVAILABLE
        colregs: Any = NOT_AVAILABLE
        belief: Any = NOT_AVAILABLE
        if decision is not None:
            action = {"requested_action": _plain(getattr(getattr(decision, "gate", decision), "selected_action", decision))}
            gate = getattr(decision, "gate", None)
            risk = {"short_term_cvar": _plain([getattr(x, "upper_tail_cvar", NOT_AVAILABLE) for x in getattr(decision, "short_term_risk", ())]),
                    "collision_probability": _plain([getattr(x, "predicted_collision_probability", NOT_AVAILABLE) for x in getattr(decision, "short_term_risk", ())]),
                    "long_term_cvar": _plain(getattr(decision, "long_term_cvar", NOT_AVAILABLE)),
                    "short_safe_mask": _plain(getattr(gate, "short_term_safe_actions", NOT_AVAILABLE)),
                    "long_safe_mask": _plain(getattr(gate, "long_term_safe_actions", NOT_AVAILABLE)),
                    "combined_safe_mask": _plain(getattr(gate, "safe_actions", NOT_AVAILABLE))}
            colregs = {"scores": _plain(getattr(decision, "colregs_scores", NOT_AVAILABLE)),
                       "contexts": _plain(getattr(decision, "rule_contexts", NOT_AVAILABLE)),
                       "emergency": bool(getattr(decision, "emergency", False))}
        beliefs = getattr(observation, "belief_summaries", ())
        if beliefs:
            belief = _plain(beliefs)
        outcome = {}
        if result is not None:
            applied = getattr(getattr(result, "info", None), "action", None)
            if applied is not None:
                action = {**({} if action == NOT_AVAILABLE else action),
                          "resolved_action": _plain(getattr(applied, "selected_index", NOT_AVAILABLE)),
                          "executed_action": _plain(getattr(applied, "selected_index", NOT_AVAILABLE)),
                          "executed_command": {"longitudinal": _plain(getattr(applied, "applied_longitudinal_command", NOT_AVAILABLE)),
                                                "yaw_rate": _plain(getattr(applied, "applied_yaw_rate_command", NOT_AVAILABLE))}}
            outcome = {"navigation_reward": _plain(getattr(result, "navigation_reward", NOT_AVAILABLE)),
                       "actual_safety_cost": _plain(getattr(result, "actual_safety_cost", NOT_AVAILABLE)),
                       "terminated": _plain(getattr(result, "terminated", NOT_AVAILABLE)),
                       "truncated": _plain(getattr(result, "truncated", NOT_AVAILABLE)),
                       "diagnostics": _plain(getattr(result, "info", NOT_AVAILABLE))}
        if ground_truth is not None and not self.trace.oracle:
            raise PermissionError("ground truth can only be recorded in an oracle trace")
        step = StepTrace(float(time.time() if timestamp is None else timestamp), int(episode_step),
                         ownship=ownship, targets=tuple(targets), target_histories=histories,
                         obstacles=obstacles, belief=belief,
                         prediction=_plain(prediction) if prediction is not None else NOT_AVAILABLE,
                         risk=risk, colregs=colregs, action=action, outcome=outcome,
                         ground_truth=_plain(ground_truth) if ground_truth is not None else NOT_AVAILABLE)
        self.trace.append(step)
        return step

    def snapshot(self) -> EpisodeTrace:
        """Return the current trace; recording remains separate from the run."""
        return self.trace

    def record_payload(self, payload: TraceStepPayload) -> StepTrace:
        """Record an evaluator payload without accessing live run objects."""
        step = StepTrace(
            timestamp=float(payload.timestamp), episode_step=int(payload.episode_step),
            ownship=dict(payload.pre_decision_state.get("ownship", {})),
            targets=tuple(payload.pre_decision_state.get("targets", ())),
            target_histories=tuple(payload.pre_decision_state.get("target_histories", ())),
            obstacles=tuple(payload.pre_decision_state.get("obstacles", ())),
            belief=payload.decision_outputs.get("belief", NOT_AVAILABLE),
            prediction=payload.decision_outputs.get("prediction", NOT_AVAILABLE),
            risk=payload.decision_outputs.get("risk", NOT_AVAILABLE),
            colregs=payload.decision_outputs.get("colregs", NOT_AVAILABLE),
            action=dict(payload.executed_command) if payload.executed_command else NOT_AVAILABLE,
            outcome=dict(payload.post_step_state.get("outcome", {})),
            ground_truth=payload.ground_truth,
        )
        self.trace.append(step)
        return step
