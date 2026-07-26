"""Configured 15-action grid and temporal command constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from acbr_siqn.environment.contracts import ActionDecision, ActionSpec


LONGITUDINAL_ORDER = ("decelerate", "maintain", "accelerate")
YAW_ORDER = (
    "hard_port",
    "soft_port",
    "straight",
    "soft_starboard",
    "hard_starboard",
)


class DiscreteManeuverSpace:
    """Three longitudinal by five yaw-rate commands, all sourced from config."""

    def __init__(self, config: dict[str, Any]):
        longitudinal = config["longitudinal_commands"]
        yaw = config["yaw_rate_commands"]
        self.actions = tuple(
            ActionSpec(
                index=index,
                longitudinal_name=longitudinal_name,
                yaw_name=yaw_name,
                longitudinal_command=float(longitudinal[longitudinal_name]),
                yaw_rate_command=float(yaw[yaw_name]),
            )
            for index, (longitudinal_name, yaw_name) in enumerate(
                (longitudinal_name, yaw_name)
                for longitudinal_name in LONGITUDINAL_ORDER
                for yaw_name in YAW_ORDER
            )
        )
        if len(self.actions) != 15:
            raise ValueError("the ACBR action grid must contain exactly 15 actions")
        self.neutral_index = next(
            action.index
            for action in self.actions
            if action.longitudinal_name == "maintain" and action.yaw_name == "straight"
        )

    @property
    def n(self) -> int:
        """Number of discrete actions."""

        return len(self.actions)

    def decode(self, index: int) -> ActionSpec:
        """Return one action after validating its integer index."""

        if not isinstance(index, (int, np.integer)):
            raise TypeError("action index must be an integer")
        if index < 0 or index >= self.n:
            raise IndexError(f"action index {index} is outside [0, {self.n})")
        return self.actions[int(index)]


@dataclass
class _PendingSwitch:
    index: int
    count: int


@dataclass
class _PendingYawSign:
    sign: int
    count: int


class CommandConstraintController:
    """Apply action hold, hysteresis, command-rate limits, and emergency override."""

    def __init__(self, action_space: DiscreteManeuverSpace, config: dict[str, Any]):
        self.action_space = action_space
        self.max_longitudinal_delta = float(config["max_longitudinal_command_delta"])
        self.max_yaw_delta = float(config["max_yaw_rate_command_delta"])
        self.minimum_hold_steps = int(config["minimum_action_hold_steps"])
        self.hysteresis_steps = int(config["switch_hysteresis_steps"])
        self.opposite_yaw_confirmation_steps = int(
            config.get("opposite_yaw_confirmation_steps", 1)
        )
        if self.opposite_yaw_confirmation_steps < 1:
            raise ValueError("opposite_yaw_confirmation_steps must be at least one")
        self.emergency_bypasses_rate_limits = bool(
            config.get("emergency_bypasses_rate_limits", False)
        )
        self.reset()

    def reset(self) -> None:
        """Reset to the configured maintain/straight action."""

        self.current_action_index = self.action_space.neutral_index
        neutral = self.action_space.decode(self.current_action_index)
        self.applied_longitudinal_command = neutral.longitudinal_command
        self.applied_yaw_rate_command = neutral.yaw_rate_command
        self.steps_since_switch = self.minimum_hold_steps
        self.pending: _PendingSwitch | None = None
        self.pending_yaw_sign: _PendingYawSign | None = None

    def decide(self, requested_index: int, emergency: bool = False) -> ActionDecision:
        """Resolve one discrete request into a physically applied command."""

        requested = self.action_space.decode(requested_index)
        selected_index = self.current_action_index
        switched = False
        held = False
        yaw_reversal_held = False
        current = self.action_space.decode(self.current_action_index)
        current_yaw_sign = int(np.sign(current.yaw_rate_command))
        requested_yaw_sign = int(np.sign(requested.yaw_rate_command))
        opposite_yaw = current_yaw_sign * requested_yaw_sign < 0

        if emergency:
            self.pending_yaw_sign = None
        elif opposite_yaw and self.opposite_yaw_confirmation_steps > 1:
            if (
                self.pending_yaw_sign is not None
                and self.pending_yaw_sign.sign == requested_yaw_sign
            ):
                self.pending_yaw_sign.count += 1
            else:
                self.pending_yaw_sign = _PendingYawSign(requested_yaw_sign, 1)
            if (
                self.pending_yaw_sign.count
                < self.opposite_yaw_confirmation_steps
            ):
                held = True
                yaw_reversal_held = True
                self.pending = None
            else:
                self.pending_yaw_sign = None
        else:
            self.pending_yaw_sign = None

        if emergency:
            selected_index = requested.index
            switched = selected_index != self.current_action_index
            self.pending = None
        elif yaw_reversal_held:
            pass
        elif requested.index == self.current_action_index:
            self.pending = None
        elif self.steps_since_switch < self.minimum_hold_steps:
            held = True
            self.pending = None
        else:
            if self.pending is not None and self.pending.index == requested.index:
                self.pending.count += 1
            else:
                self.pending = _PendingSwitch(requested.index, 1)
            if self.pending.count >= self.hysteresis_steps:
                selected_index = requested.index
                switched = True
                self.pending = None
            else:
                held = True

        if switched:
            self.current_action_index = selected_index
            self.steps_since_switch = 1
        else:
            self.steps_since_switch += 1

        selected = self.action_space.decode(self.current_action_index)
        previous_longitudinal = self.applied_longitudinal_command
        previous_yaw = self.applied_yaw_rate_command
        if emergency and self.emergency_bypasses_rate_limits:
            applied_longitudinal = selected.longitudinal_command
            applied_yaw = selected.yaw_rate_command
        else:
            applied_longitudinal = float(
                np.clip(
                    selected.longitudinal_command,
                    previous_longitudinal - self.max_longitudinal_delta,
                    previous_longitudinal + self.max_longitudinal_delta,
                )
            )
            applied_yaw = float(
                np.clip(
                    selected.yaw_rate_command,
                    previous_yaw - self.max_yaw_delta,
                    previous_yaw + self.max_yaw_delta,
                )
            )
        self.applied_longitudinal_command = applied_longitudinal
        self.applied_yaw_rate_command = applied_yaw

        return ActionDecision(
            requested_index=requested.index,
            selected_index=self.current_action_index,
            applied_longitudinal_command=applied_longitudinal,
            applied_yaw_rate_command=applied_yaw,
            previous_longitudinal_command=previous_longitudinal,
            previous_yaw_rate_command=previous_yaw,
            switched=switched,
            held=held,
            emergency_interruption=bool(emergency),
        )
