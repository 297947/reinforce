"""Encounter phase and target compliance state for Phase 5."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import numpy as np

from acbr_siqn.colregs.encounter_classifier import (
    EncounterAssessment,
    EncounterType,
)
from acbr_siqn.colregs.responsibility import OwnshipResponsibility
from acbr_siqn.environment.ego_vessel import wrap_angle


class EncounterPhase(str, Enum):
    """Required state-machine phases for rule-aware decisions."""

    NO_RISK = "NO_RISK"
    RESPONSIBILITY_ESTABLISHED = "RESPONSIBILITY_ESTABLISHED"
    NORMAL_MANEUVER = "NORMAL_MANEUVER"
    TARGET_NON_COMPLIANCE = "TARGET_NON_COMPLIANCE"
    EMERGENCY = "EMERGENCY"


@dataclass(frozen=True)
class TargetComplianceEstimate:
    """Observable target compliance diagnostic, independent of maneuver belief."""

    target_id: str
    probability: float
    observed_heading_change: float
    expected_behavior: str


class TargetComplianceEstimator:
    """Estimate stand-on/give-way behavior from recent observed headings."""

    def __init__(self, config: dict[str, Any]):
        self.yaw_threshold = float(config["compliance_yaw_threshold"])

    def estimate(
        self,
        target_id: str,
        history_states: Sequence[tuple[float, ...]],
        ownship_responsibility: OwnshipResponsibility,
    ) -> TargetComplianceEstimate:
        """Return a bounded compliance estimate without behavior-family labels."""

        heading_change = 0.0
        if len(history_states) >= 2:
            heading_change = wrap_angle(
                float(history_states[-1][2]) - float(history_states[-2][2])
            )
        if ownship_responsibility is OwnshipResponsibility.GIVE_WAY:
            expected = "TARGET_STAND_ON"
            probability = float(
                np.clip(1.0 - abs(heading_change) / self.yaw_threshold, 0.0, 1.0)
            )
        elif ownship_responsibility in {
            OwnshipResponsibility.STAND_ON,
            OwnshipResponsibility.MUTUAL,
        }:
            expected = "TARGET_STARBOARD_GIVE_WAY"
            if heading_change <= -self.yaw_threshold:
                probability = 1.0
            elif heading_change >= self.yaw_threshold:
                probability = 0.0
            else:
                probability = float(
                    np.clip(
                        0.5 - 0.5 * heading_change / self.yaw_threshold,
                        0.0,
                        1.0,
                    )
                )
        else:
            expected = "NONE"
            probability = 1.0
        return TargetComplianceEstimate(
            target_id=str(target_id),
            probability=probability,
            observed_heading_change=float(heading_change),
            expected_behavior=expected,
        )


@dataclass
class _PhaseState:
    phase: EncounterPhase = EncounterPhase.NO_RISK
    active_steps: int = 0


class EncounterPhaseMachine:
    """Maintain explicit encounter phase per target vessel."""

    def __init__(self, config: dict[str, Any]):
        self.compliance_timeout_steps = int(config["compliance_timeout_steps"])
        self.noncompliance_probability_threshold = float(
            config["noncompliance_probability_threshold"]
        )
        self._states: dict[str, _PhaseState] = {}

    def reset(self) -> None:
        self._states.clear()

    def state_dict(self) -> dict[str, dict[str, object]]:
        """Return a serializable copy of per-target phase state."""

        return {
            target_id: {
                "phase": state.phase.value,
                "active_steps": int(state.active_steps),
            }
            for target_id, state in self._states.items()
        }

    def load_state_dict(self, state: dict[str, dict[str, object]]) -> None:
        """Restore per-target phase state after explicit validation."""

        if not isinstance(state, dict):
            raise ValueError("encounter phase state must be a dictionary")
        restored: dict[str, _PhaseState] = {}
        for target_id, item in state.items():
            if not isinstance(target_id, str) or not isinstance(item, dict):
                raise ValueError("encounter phase state entry is invalid")
            active_steps = item.get("active_steps")
            if not isinstance(active_steps, int) or active_steps < 0:
                raise ValueError("encounter active_steps must be non-negative")
            restored[target_id] = _PhaseState(
                phase=EncounterPhase(str(item.get("phase"))),
                active_steps=active_steps,
            )
        self._states = restored

    def update(
        self,
        assessment: EncounterAssessment,
        ownship_responsibility: OwnshipResponsibility,
        compliance: TargetComplianceEstimate,
        emergency: bool = False,
    ) -> EncounterPhase:
        """Advance one target's phase using geometry and separate compliance."""

        state = self._states.setdefault(assessment.target_id, _PhaseState())
        if assessment.encounter_type is EncounterType.CLEAR:
            state.phase = EncounterPhase.NO_RISK
            state.active_steps = 0
        elif emergency:
            state.phase = EncounterPhase.EMERGENCY
            state.active_steps += 1
        else:
            state.active_steps += 1
            if state.active_steps == 1:
                state.phase = EncounterPhase.RESPONSIBILITY_ESTABLISHED
            elif (
                ownship_responsibility
                in {OwnshipResponsibility.STAND_ON, OwnshipResponsibility.MUTUAL}
                and state.active_steps > self.compliance_timeout_steps
                and compliance.probability
                <= self.noncompliance_probability_threshold
            ):
                state.phase = EncounterPhase.TARGET_NON_COMPLIANCE
            else:
                state.phase = EncounterPhase.NORMAL_MANEUVER
        return state.phase
