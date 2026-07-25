"""Independent scripted target-vessel behavior policies for Phase 1."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class TargetBehaviorKind(str, Enum):
    """Required high-level target behavior families."""

    CV = "CV"
    CA_POSITIVE = "CA_POSITIVE"
    CA_NEGATIVE = "CA_NEGATIVE"
    CT_LEFT = "CT_LEFT"
    CT_RIGHT = "CT_RIGHT"
    COLREGS_COMPLIANT = "COLREGS_COMPLIANT"
    DELAYED_COMPLIANCE = "DELAYED_COMPLIANCE"
    NON_COOPERATIVE = "NON_COOPERATIVE"
    SUDDEN_SWITCH = "SUDDEN_SWITCH"
    SINGLE_MANEUVER = "SINGLE_MANEUVER"
    UNSEEN_TEST_BEHAVIOR = "UNSEEN_TEST_BEHAVIOR"
    RESIDUAL_RESPONSE = "RESIDUAL_RESPONSE"


@dataclass(frozen=True)
class BehaviorCommand:
    """Target acceleration and yaw-rate command."""

    acceleration: float
    yaw_rate: float


@dataclass(frozen=True)
class BehaviorContext:
    """Information available to one independent target policy."""

    step_index: int
    target_position: tuple[float, float]
    target_velocity: tuple[float, float]
    target_heading: float
    target_speed: float
    ownship_position: tuple[float, float]
    ownship_velocity: tuple[float, float]
    ownship_heading: float
    ownship_speed_command: float = 0.0
    ownship_yaw_rate_command: float = 0.0


def _cpa(context: BehaviorContext) -> tuple[float, float]:
    relative_position = np.asarray(context.ownship_position) - np.asarray(
        context.target_position
    )
    relative_velocity = np.asarray(context.ownship_velocity) - np.asarray(
        context.target_velocity
    )
    velocity_squared = float(np.dot(relative_velocity, relative_velocity))
    if velocity_squared <= 1e-12:
        return float(np.linalg.norm(relative_position)), float("inf")
    tcpa = -float(np.dot(relative_position, relative_velocity)) / velocity_squared
    dcpa = float(np.linalg.norm(relative_position + max(tcpa, 0.0) * relative_velocity))
    return dcpa, tcpa


class TargetBehavior(ABC):
    """Public interface implemented by every independent target policy."""

    kind: TargetBehaviorKind

    def __init__(self, max_acceleration: float, max_yaw_rate: float):
        self.max_acceleration = float(max_acceleration)
        self.max_yaw_rate = float(max_yaw_rate)

    def reset(self) -> None:
        """Reset per-episode behavior state."""

    @abstractmethod
    def command(self, context: BehaviorContext) -> BehaviorCommand:
        """Return a bounded command for the current target only."""


class CVBehavior(TargetBehavior):
    kind = TargetBehaviorKind.CV

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        return BehaviorCommand(0.0, 0.0)


class CAPositiveBehavior(TargetBehavior):
    kind = TargetBehaviorKind.CA_POSITIVE

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        return BehaviorCommand(self.max_acceleration, 0.0)


class CANegativeBehavior(TargetBehavior):
    kind = TargetBehaviorKind.CA_NEGATIVE

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        return BehaviorCommand(-self.max_acceleration, 0.0)


class CTLeftBehavior(TargetBehavior):
    kind = TargetBehaviorKind.CT_LEFT

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        return BehaviorCommand(0.0, self.max_yaw_rate)


class CTRightBehavior(TargetBehavior):
    kind = TargetBehaviorKind.CT_RIGHT

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        return BehaviorCommand(0.0, -self.max_yaw_rate)


class ColregsCompliantBehavior(TargetBehavior):
    kind = TargetBehaviorKind.COLREGS_COMPLIANT

    def __init__(
        self,
        max_acceleration: float,
        max_yaw_rate: float,
        risk_range: float = 15.0,
        risk_dcpa: float = 4.0,
    ):
        super().__init__(max_acceleration, max_yaw_rate)
        self.risk_range = float(risk_range)
        self.risk_dcpa = float(risk_dcpa)

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        dcpa, tcpa = _cpa(context)
        separation = float(
            np.linalg.norm(
                np.asarray(context.ownship_position) - np.asarray(context.target_position)
            )
        )
        if 0.0 <= tcpa and separation <= self.risk_range and dcpa <= self.risk_dcpa:
            return BehaviorCommand(0.0, -self.max_yaw_rate)
        return BehaviorCommand(0.0, 0.0)


class DelayedComplianceBehavior(ColregsCompliantBehavior):
    kind = TargetBehaviorKind.DELAYED_COMPLIANCE

    def __init__(
        self,
        max_acceleration: float,
        max_yaw_rate: float,
        delay_steps: int = 5,
        **kwargs: Any,
    ):
        super().__init__(max_acceleration, max_yaw_rate, **kwargs)
        self.delay_steps = int(delay_steps)

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        if context.step_index < self.delay_steps:
            return BehaviorCommand(0.0, 0.0)
        return super().command(context)


class NonCooperativeBehavior(ColregsCompliantBehavior):
    kind = TargetBehaviorKind.NON_COOPERATIVE

    def __init__(self, *args: Any, hold_course: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.hold_course = bool(hold_course)

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        if self.hold_course:
            return BehaviorCommand(0.0, 0.0)
        compliant = super().command(context)
        if compliant.yaw_rate < 0.0:
            return BehaviorCommand(0.0, self.max_yaw_rate)
        return BehaviorCommand(0.0, 0.0)


class SuddenSwitchBehavior(TargetBehavior):
    kind = TargetBehaviorKind.SUDDEN_SWITCH

    def __init__(
        self,
        max_acceleration: float,
        max_yaw_rate: float,
        switch_step: int = 5,
        after_behavior: str = "CT_RIGHT",
    ):
        super().__init__(max_acceleration, max_yaw_rate)
        if after_behavior == TargetBehaviorKind.SUDDEN_SWITCH.value:
            raise ValueError("SUDDEN_SWITCH cannot recursively switch to itself")
        self.switch_step = int(switch_step)
        self.after = create_target_behavior(
            after_behavior, max_acceleration, max_yaw_rate, {}
        )

    def reset(self) -> None:
        self.after.reset()

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        if context.step_index < self.switch_step:
            return BehaviorCommand(0.0, 0.0)
        return self.after.command(context)


class SingleManeuverBehavior(TargetBehavior):
    """Apply one bounded acceleration/yaw burst, then hold the resulting motion."""

    kind = TargetBehaviorKind.SINGLE_MANEUVER

    def __init__(
        self,
        max_acceleration: float,
        max_yaw_rate: float,
        trigger_step: int = 8,
        duration_steps: int = 4,
        acceleration_fraction: float = 0.0,
        yaw_rate_fraction: float = 0.0,
    ):
        super().__init__(max_acceleration, max_yaw_rate)
        if trigger_step < 1:
            raise ValueError("single maneuver trigger_step must allow pre-event history")
        if duration_steps < 1:
            raise ValueError("single maneuver duration_steps must be positive")
        if abs(acceleration_fraction) > 1.0 or abs(yaw_rate_fraction) > 1.0:
            raise ValueError("single maneuver command fractions must lie in [-1,1]")
        self.trigger_step = int(trigger_step)
        self.duration_steps = int(duration_steps)
        self.acceleration_fraction = float(acceleration_fraction)
        self.yaw_rate_fraction = float(yaw_rate_fraction)

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        active = self.trigger_step <= context.step_index < (
            self.trigger_step + self.duration_steps
        )
        if not active:
            return BehaviorCommand(0.0, 0.0)
        return BehaviorCommand(
            self.max_acceleration * self.acceleration_fraction,
            self.max_yaw_rate * self.yaw_rate_fraction,
        )


class UnseenTestBehavior(TargetBehavior):
    kind = TargetBehaviorKind.UNSEEN_TEST_BEHAVIOR

    def __init__(
        self,
        max_acceleration: float,
        max_yaw_rate: float,
        acceleration_frequency: float = 0.31,
        yaw_frequency: float = 0.17,
    ):
        super().__init__(max_acceleration, max_yaw_rate)
        self.acceleration_frequency = float(acceleration_frequency)
        self.yaw_frequency = float(yaw_frequency)

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        return BehaviorCommand(
            self.max_acceleration
            * float(np.sin(self.acceleration_frequency * context.step_index)),
            self.max_yaw_rate * float(np.sin(self.yaw_frequency * context.step_index)),
        )


class ResidualResponseBehavior(TargetBehavior):
    """Explicit simulator response mechanisms used only for residual data."""

    kind = TargetBehaviorKind.RESIDUAL_RESPONSE

    def __init__(
        self,
        max_acceleration: float,
        max_yaw_rate: float,
        response_style: str = "colregs_compliant",
        delay_steps: int = 4,
        emergency_distance: float = 10.0,
        command_threshold: float = 0.04,
    ):
        super().__init__(max_acceleration, max_yaw_rate)
        allowed = {
            "colregs_compliant",
            "delayed_compliance",
            "emergency_close_quarters",
            "early_give_way_hold",
            "maneuver_after_inaction",
            "return_to_course",
        }
        if response_style not in allowed:
            raise ValueError(f"unsupported residual response style {response_style!r}")
        self.response_style = response_style
        self.delay_steps = int(delay_steps)
        self.emergency_distance = float(emergency_distance)
        self.command_threshold = float(command_threshold)
        self._maneuver_observed = False

    def reset(self) -> None:
        self._maneuver_observed = False

    def command(self, context: BehaviorContext) -> BehaviorCommand:
        yaw = float(context.ownship_yaw_rate_command)
        speed = float(context.ownship_speed_command)
        give_way = yaw < -self.command_threshold or speed < -self.command_threshold
        inactive = abs(yaw) <= self.command_threshold and speed >= -self.command_threshold
        separation = float(
            np.linalg.norm(
                np.asarray(context.ownship_position)
                - np.asarray(context.target_position)
            )
        )
        if self.response_style == "delayed_compliance" and (
            context.step_index < self.delay_steps
        ):
            return BehaviorCommand(0.0, 0.0)
        if self.response_style == "emergency_close_quarters":
            if separation <= self.emergency_distance:
                return (
                    BehaviorCommand(-self.max_acceleration, 0.0)
                    if give_way
                    else BehaviorCommand(0.0, -self.max_yaw_rate)
                )
            return BehaviorCommand(0.0, 0.0)
        if self.response_style == "early_give_way_hold":
            return (
                BehaviorCommand(0.0, 0.0)
                if give_way
                else BehaviorCommand(0.0, -self.max_yaw_rate)
            )
        if self.response_style == "maneuver_after_inaction":
            return (
                BehaviorCommand(0.0, -self.max_yaw_rate)
                if inactive
                else BehaviorCommand(0.0, 0.0)
            )
        if self.response_style == "return_to_course":
            if give_way:
                self._maneuver_observed = True
                return BehaviorCommand(0.0, -self.max_yaw_rate)
            if self._maneuver_observed and inactive:
                return BehaviorCommand(0.0, self.max_yaw_rate)
            return BehaviorCommand(0.0, 0.0)
        return (
            BehaviorCommand(0.0, 0.0)
            if give_way
            else BehaviorCommand(0.0, -self.max_yaw_rate)
        )


BEHAVIOR_CLASSES: dict[TargetBehaviorKind, type[TargetBehavior]] = {
    TargetBehaviorKind.CV: CVBehavior,
    TargetBehaviorKind.CA_POSITIVE: CAPositiveBehavior,
    TargetBehaviorKind.CA_NEGATIVE: CANegativeBehavior,
    TargetBehaviorKind.CT_LEFT: CTLeftBehavior,
    TargetBehaviorKind.CT_RIGHT: CTRightBehavior,
    TargetBehaviorKind.COLREGS_COMPLIANT: ColregsCompliantBehavior,
    TargetBehaviorKind.DELAYED_COMPLIANCE: DelayedComplianceBehavior,
    TargetBehaviorKind.NON_COOPERATIVE: NonCooperativeBehavior,
    TargetBehaviorKind.SUDDEN_SWITCH: SuddenSwitchBehavior,
    TargetBehaviorKind.SINGLE_MANEUVER: SingleManeuverBehavior,
    TargetBehaviorKind.UNSEEN_TEST_BEHAVIOR: UnseenTestBehavior,
    TargetBehaviorKind.RESIDUAL_RESPONSE: ResidualResponseBehavior,
}


def create_target_behavior(
    behavior: str | TargetBehaviorKind,
    max_acceleration: float,
    max_yaw_rate: float,
    parameters: dict[str, Any] | None = None,
) -> TargetBehavior:
    """Create a fresh independent behavior policy from its configured name."""

    try:
        kind = TargetBehaviorKind(behavior)
    except ValueError as exc:
        names = ", ".join(item.value for item in TargetBehaviorKind)
        raise ValueError(f"unknown target behavior {behavior!r}; expected one of {names}") from exc
    behavior_class = BEHAVIOR_CLASSES[kind]
    return behavior_class(
        max_acceleration=max_acceleration,
        max_yaw_rate=max_yaw_rate,
        **dict(parameters or {}),
    )
