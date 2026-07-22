"""Versioned replay contract with separate task reward and actual safety cost."""

from __future__ import annotations

import copy
import pickle
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from acbr_siqn.environment.contracts import SceneObservation


REPLAY_BUFFER_VERSION = 1
ACTUAL_SAFETY_COST_SOURCE = "environment_actual"


class ReplayVersionError(ValueError):
    """Raised instead of silently loading an incompatible replay schema."""


@dataclass(frozen=True)
class Transition:
    """One ACBR transition with separate learning signals."""

    observation: SceneObservation
    action: int
    navigation_reward: float
    actual_safety_cost: float
    next_observation: SceneObservation
    terminated: bool
    truncated: bool
    requested_action: int | None = None
    resolved_action: int | None = None
    executed_command: tuple[float, float] | None = None
    safety_components: tuple[float, float, float] | None = None
    safety_cost_source: str = ACTUAL_SAFETY_COST_SOURCE
    belief_summary: object | None = None
    encounter_phase: str | None = None
    short_term_cvar: float | None = None
    predicted_collision_probability: float | None = None
    colregs_score: float | None = None
    scenario_id: str | None = None
    behavior_family: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action, (int, np.integer)) or self.action < 0:
            raise ValueError("transition action must be a non-negative integer")
        signals = (self.navigation_reward, self.actual_safety_cost)
        if not np.isfinite(np.asarray(signals, dtype=np.float64)).all():
            raise ValueError("transition reward and safety cost must be finite")
        if self.actual_safety_cost < 0.0:
            raise ValueError("actual safety cost must be non-negative")
        for name in ("requested_action", "resolved_action"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, np.integer)) or not 0 <= int(value) < 15):
                raise ValueError(f"transition {name} must lie in [0, 15)")
        if self.executed_command is not None:
            if len(self.executed_command) != 2 or not np.isfinite(self.executed_command).all():
                raise ValueError("executed_command must be a finite (speed, yaw-rate) pair")
        if self.safety_components is not None:
            if len(self.safety_components) != 3 or not np.isfinite(self.safety_components).all() or any(value < 0.0 for value in self.safety_components):
                raise ValueError("safety_components must be three finite non-negative values")
        if self.safety_cost_source != ACTUAL_SAFETY_COST_SOURCE:
            raise ValueError(
                "safety_cost_source must be 'environment_actual'; predicted risk "
                "cannot be used as the Bellman one-step cost"
            )
        for name in ("short_term_cvar", "predicted_collision_probability", "colregs_score"):
            value = getattr(self, name)
            if value is not None and not np.isfinite(value):
                raise ValueError(f"transition diagnostic {name} must be finite")


class ReplayBuffer:
    """Fixed-capacity deterministic replay buffer with versioned persistence."""

    version = REPLAY_BUFFER_VERSION

    def __init__(self, capacity: int, batch_size: int, seed: int):
        if capacity <= 0 or batch_size <= 0:
            raise ValueError("replay capacity and batch size must be positive")
        if batch_size > capacity:
            raise ValueError("replay batch size cannot exceed capacity")
        self.capacity = int(capacity)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._memory: deque[Transition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._memory)

    def add(self, transition: Transition) -> None:
        """Add a validated transition."""

        if not isinstance(transition, Transition):
            raise TypeError("replay accepts only Transition instances")
        self._memory.append(transition)

    def sample(self, batch_size: int | None = None) -> list[Transition]:
        """Sample without replacement using the buffer-local RNG."""

        count = self.batch_size if batch_size is None else int(batch_size)
        if count <= 0:
            raise ValueError("sample size must be positive")
        if len(self._memory) < count:
            raise ValueError(
                f"replay contains {len(self._memory)} transitions, cannot sample {count}"
            )
        indices = self._rng.choice(len(self._memory), size=count, replace=False)
        memory = list(self._memory)
        return [memory[int(index)] for index in indices]

    def state_dict(self) -> dict[str, object]:
        """Return a self-describing serializable replay state."""

        return {
            "version": self.version,
            "capacity": self.capacity,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "transitions": list(self._memory),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "ReplayBuffer":
        """Restore replay state or fail clearly on schema mismatch."""

        version = state.get("version")
        if version != REPLAY_BUFFER_VERSION:
            raise ReplayVersionError(
                f"replay version {version!r} is incompatible; expected "
                f"{REPLAY_BUFFER_VERSION}"
            )
        buffer = cls(
            capacity=int(state["capacity"]),
            batch_size=int(state["batch_size"]),
            seed=int(state["seed"]),
        )
        transitions = state.get("transitions")
        if not isinstance(transitions, list):
            raise ValueError("serialized replay transitions must be a list")
        for transition in transitions:
            buffer.add(transition)
        rng_state = state.get("rng_state")
        if rng_state is not None:
            if not isinstance(rng_state, dict):
                raise ValueError("serialized replay RNG state must be a dictionary")
            buffer._rng.bit_generator.state = copy.deepcopy(rng_state)
        return buffer

    def save(self, path: str | Path) -> None:
        """Persist the versioned replay state."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            pickle.dump(self.state_dict(), stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "ReplayBuffer":
        """Load a local replay file with explicit schema validation."""

        source = Path(path)
        with source.open("rb") as stream:
            state = pickle.load(stream)
        if not isinstance(state, dict):
            raise ValueError("serialized replay root must be a dictionary")
        return cls.from_state_dict(state)
