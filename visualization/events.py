"""Deterministic event extraction from saved trace fields."""

from __future__ import annotations

from typing import Any, Mapping
import numpy as np

from .trace_schema import EpisodeTrace


def detect_events(trace: EpisodeTrace, *, unknown_threshold: float = 0.5,
                  switch_probability_threshold: float = 0.5,
                  risk_rank_tolerance: float = 0.0) -> list[dict[str, Any]]:
    """Detect only events supported by values present in the trace."""
    events: list[dict[str, Any]] = []

    def add(name: str, step: int, source: str, threshold: Any, reason: str) -> None:
        item = trace.steps[step]
        events.append({"event": name, "step": int(item.episode_step),
                       "timestamp": float(item.timestamp), "source_field": source,
                       "threshold": threshold, "trigger_reason": reason})

    previous_unknown = False
    previous_switch = False
    previous_rank: tuple[int, ...] | None = None
    previous_action: Any = None
    previous_safe: tuple[Any, ...] | None = None
    for index, item in enumerate(trace.steps):
        beliefs = item.belief if isinstance(item.belief, list) else []
        for belief in beliefs:
            if not isinstance(belief, dict):
                continue
            if float(belief.get("switch_probability", 0.0)) >= switch_probability_threshold and not previous_switch:
                add("switch_probability_peak", index, "belief.switch_probability", switch_probability_threshold, "threshold crossed")
                previous_switch = True
            if float(belief.get("unknown_probability", 0.0)) >= unknown_threshold and not previous_unknown:
                add("unknown_threshold_crossing", index, "belief.unknown_probability", unknown_threshold, "threshold crossed")
                previous_unknown = True
        truth = item.ground_truth if isinstance(item.ground_truth, list) else []
        if index and truth and isinstance(trace.steps[index - 1].ground_truth, list):
            old = {str(x.get("target_id")): x.get("maneuver_mode") for x in trace.steps[index - 1].ground_truth if isinstance(x, dict)}
            new = {str(x.get("target_id")): x.get("maneuver_mode") for x in truth if isinstance(x, dict)}
            if any(old.get(key) != value for key, value in new.items() if key in old):
                add("ground_truth_switch_event", index, "ground_truth.maneuver_mode", "mode change", "oracle mode changed")
        if isinstance(item.risk, dict):
            values = np.asarray(item.risk.get("short_term_cvar", []), dtype=float)
            if values.size == 15:
                rank = tuple(np.argsort(values, kind="stable").tolist())
                if previous_rank is not None and rank != previous_rank:
                    add("risk_rank_change", index, "risk.short_term_cvar", risk_rank_tolerance, "candidate ordering changed")
                previous_rank = rank
            safe = tuple(item.risk.get("combined_safe_mask", ()))
            if previous_safe is not None and safe != previous_safe:
                add("safe_set_change", index, "risk.combined_safe_mask", "mask changed", "A_safe changed")
            previous_safe = safe
            if safe and not any(safe):
                add("safe_set_empty", index, "risk.combined_safe_mask", False, "A_safe is empty")
            short = item.risk.get("short_safe_mask", ())
            long = item.risk.get("long_safe_mask", ())
            if short and any(not value for value in short):
                add("short_gate_rejection", index, "risk.short_safe_mask", True, "at least one candidate rejected")
            if long and any(not value for value in long):
                add("long_gate_rejection", index, "risk.long_safe_mask", True, "at least one candidate rejected")
        if isinstance(item.action, dict):
            action = item.action.get("executed_action", item.action.get("requested_action"))
            if previous_action is not None and action != previous_action:
                add("selected_action_change", index, "action.executed_action", "previous action", "executed action changed")
            previous_action = action
        outcome = item.outcome if isinstance(item.outcome, dict) else {}
        if outcome.get("actual_safety_cost", 0.0) and float(outcome.get("actual_safety_cost", 0.0)) > 0.0:
            add("minimum_separation", index, "outcome.actual_safety_cost", ">0", "safety cost observed")
        if outcome.get("termination_reason") in {"collision", "goal", "time_limit"}:
            name = {"collision": "collision", "goal": "success", "time_limit": "timeout"}[outcome["termination_reason"]]
            add(name, index, "outcome.termination_reason", outcome["termination_reason"], "episode termination")
    return events
