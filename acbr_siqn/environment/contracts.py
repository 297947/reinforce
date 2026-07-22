"""Typed environment data contracts through Phase 7."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from acbr_siqn.belief.mode_definitions import ManeuverBelief


@dataclass(frozen=True)
class ActionSpec:
    """One configured discrete ownship command."""

    index: int
    longitudinal_name: str
    yaw_name: str
    longitudinal_command: float
    yaw_rate_command: float


@dataclass(frozen=True)
class ActionDecision:
    """Requested, selected, and rate-limited command for one decision step."""

    requested_index: int
    selected_index: int
    applied_longitudinal_command: float
    applied_yaw_rate_command: float
    previous_longitudinal_command: float
    previous_yaw_rate_command: float
    switched: bool
    held: bool
    emergency_interruption: bool


@dataclass(frozen=True)
class TargetObservation:
    """Observable target state without a scripted ground-truth behavior label."""

    target_id: str
    relative_position: tuple[float, float]
    relative_velocity: tuple[float, float]
    distance: float
    bearing: float
    heading_difference: float
    speed: float


@dataclass(frozen=True)
class TargetHistory:
    """Finite target history in world coordinates."""

    target_id: str
    states: tuple[tuple[float, float, float, float, float, float], ...]


@dataclass(frozen=True)
class EncounterObservation:
    """Phase 1 geometric encounter diagnostic."""

    target_id: str
    encounter: str
    dcpa: float
    tcpa: float


@dataclass(frozen=True)
class SceneObservation:
    """Structured observation with optional per-target maneuver beliefs."""

    ownship: tuple[float, float, float, float, float, float]
    goal_relative: tuple[float, float, float, float]
    current_disturbance: tuple[float, float]
    static_obstacles: tuple[tuple[float, float, float], ...]
    targets: tuple[TargetObservation, ...]
    target_history: tuple[TargetHistory, ...]
    encounters: tuple[EncounterObservation, ...]
    belief_summaries: tuple["ManeuverBelief", ...]


@dataclass(frozen=True)
class NavigationRewardBreakdown:
    """Navigation-only reward components."""

    goal_progress: float
    goal_completion: float
    time_cost: float
    energy_cost: float
    action_smoothness: float

    @property
    def total(self) -> float:
        return (
            self.goal_progress
            + self.goal_completion
            + self.time_cost
            + self.energy_cost
            + self.action_smoothness
        )


@dataclass(frozen=True)
class SafetyCostBreakdown:
    """Actual one-step safety-cost components."""

    collision: float
    ship_domain_intrusion: float
    dangerous_cpa: float

    @property
    def total(self) -> float:
        return self.collision + self.ship_domain_intrusion + self.dangerous_cpa


@dataclass(frozen=True)
class StepDiagnostics:
    """Non-learning diagnostics kept separate from reward and safety cost."""

    navigation: NavigationRewardBreakdown
    safety: SafetyCostBreakdown
    colregs_violation_score: float
    action: ActionDecision
    termination_reason: str
    target_behaviors: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class StepResult:
    """Phase 1 transition with explicit task and actual safety signals."""

    observation: SceneObservation
    navigation_reward: float
    actual_safety_cost: float
    terminated: bool
    truncated: bool
    info: StepDiagnostics
