"""Strictly gated simulator-oracle maneuver modes and switch times."""

from __future__ import annotations

from dataclasses import dataclass, replace

from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverBelief, ManeuverMode
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.environment.contracts import SceneObservation
from acbr_siqn.environment.target_behaviors import TargetBehaviorKind


@dataclass(frozen=True)
class OracleTargetState:
    """Simulator truth that is never inserted into `SceneObservation`."""

    target_id: str
    maneuver_mode: ManeuverMode
    switch_occurred: bool
    last_switch_step: int | None
    mode_duration: int


class OracleSnapshotProvider:
    """Expose simulator truth only when `evaluation.oracle` is explicitly true."""

    def __init__(self, environment: ACBREnv, *, allow_trace: bool = False):
        self.environment = environment
        self.allow_trace = bool(allow_trace)
        self._previous_modes: dict[str, ManeuverMode] = {}
        self._last_switch_steps: dict[str, int] = {}
        self._mode_durations: dict[str, int] = {}
        self._last_snapshot_step: int | None = None
        self._cached_snapshot: tuple[OracleTargetState, ...] = ()

    @staticmethod
    def _mode(target) -> ManeuverMode:
        if target.behavior.kind is TargetBehaviorKind.UNSEEN_TEST_BEHAVIOR:
            return ManeuverMode.UNKNOWN
        command = target._last_behavior_command
        acceleration = float(command.acceleration)
        yaw_rate = float(command.yaw_rate)
        epsilon = 1.0e-12
        if abs(acceleration) > epsilon and abs(yaw_rate) > epsilon:
            return ManeuverMode.UNKNOWN
        if yaw_rate > epsilon:
            return ManeuverMode.CT_LEFT
        if yaw_rate < -epsilon:
            return ManeuverMode.CT_RIGHT
        if acceleration > epsilon:
            return ManeuverMode.CA_POSITIVE
        if acceleration < -epsilon:
            return ManeuverMode.CA_NEGATIVE
        return ManeuverMode.CV

    def snapshot(self) -> tuple[OracleTargetState, ...]:
        """Return current true modes/switch times or reject non-oracle use."""

        if (self.environment.config["evaluation"].get("oracle") is not True
                and not self.allow_trace):
            raise PermissionError(
                "oracle target modes are unavailable in normal training/deployment evaluation"
            )
        if self._last_snapshot_step == self.environment.episode_step:
            return self._cached_snapshot
        states: list[OracleTargetState] = []
        for target in self.environment.targets:
            mode = self._mode(target)
            previous = self._previous_modes.get(target.target_id)
            switched = previous is not None and previous is not mode
            if switched:
                self._last_switch_steps[target.target_id] = int(
                    self.environment.episode_step
                )
                self._mode_durations[target.target_id] = 1
            elif previous is None:
                self._mode_durations[target.target_id] = 1
            else:
                self._mode_durations[target.target_id] += 1
            self._previous_modes[target.target_id] = mode
            states.append(
                OracleTargetState(
                    target_id=target.target_id,
                    maneuver_mode=mode,
                    switch_occurred=switched,
                    last_switch_step=self._last_switch_steps.get(target.target_id),
                    mode_duration=self._mode_durations[target.target_id],
                )
            )
        self._last_snapshot_step = int(self.environment.episode_step)
        self._cached_snapshot = tuple(states)
        return self._cached_snapshot


def apply_oracle_beliefs(
    observation: SceneObservation,
    oracle_states: tuple[OracleTargetState, ...],
) -> SceneObservation:
    """Replace only mode/switch belief fields for an explicitly gated oracle run."""

    state_by_target = {state.target_id: state for state in oracle_states}
    beliefs: list[ManeuverBelief] = []
    for belief in observation.belief_summaries:
        truth = state_by_target.get(belief.target_id)
        if truth is None:
            raise ValueError("oracle state is missing a visible target belief")
        probabilities = {
            mode: float(mode is truth.maneuver_mode) for mode in ALL_MODES
        }
        beliefs.append(
            replace(
                belief,
                mode_probabilities=probabilities,
                unknown_probability=probabilities[ManeuverMode.UNKNOWN],
                switch_probability=float(truth.switch_occurred),
                mode_entropy=0.0,
                mode_duration=truth.mode_duration,
            )
        )
    return replace(observation, belief_summaries=tuple(beliefs))
