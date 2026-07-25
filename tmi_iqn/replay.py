"""Preallocated contiguous replay with explicit current and next risk context."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np


REPLAY_VERSION = 1


@dataclass(frozen=True)
class ReplayBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    alphas: np.ndarray
    next_alphas: np.ndarray
    dones: np.ndarray
    risks: np.ndarray
    innovations: np.ndarray
    base_threats: np.ndarray
    innovation_threats: np.ndarray


class ReplayBuffer:
    """Circular NumPy replay; no historical risk is recomputed from single frames."""

    version = REPLAY_VERSION

    def __init__(self, capacity: int, state_dimension: int, seed: int):
        if capacity <= 0 or state_dimension <= 0:
            raise ValueError("capacity and state_dimension must be positive")
        self.capacity = int(capacity)
        self.state_dimension = int(state_dimension)
        self.states = np.empty((capacity, state_dimension), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_states = np.empty((capacity, state_dimension), dtype=np.float32)
        self.alphas = np.empty(capacity, dtype=np.float32)
        self.next_alphas = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.risks = np.empty(capacity, dtype=np.float32)
        self.innovations = np.empty(capacity, dtype=np.float32)
        self.base_threats = np.empty(capacity, dtype=np.float32)
        self.innovation_threats = np.empty(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        alpha: float,
        next_alpha: float,
        done: bool,
        risk: float = 0.0,
        innovation: float = 0.0,
        base_threat: float = 0.0,
        innovation_threat: float = 0.0,
    ) -> None:
        """Insert one transition into preallocated storage."""

        index = self.position
        self.states[index] = np.asarray(state, dtype=np.float32)
        self.actions[index] = int(action)
        self.rewards[index] = float(reward)
        self.next_states[index] = np.asarray(next_state, dtype=np.float32)
        self.alphas[index] = float(alpha)
        self.next_alphas[index] = float(next_alpha)
        self.dones[index] = float(done)
        self.risks[index] = float(risk)
        self.innovations[index] = float(innovation)
        self.base_threats[index] = float(base_threat)
        self.innovation_threats[index] = float(innovation_threat)
        if not 0.0 < self.alphas[index] <= 1.0 or not 0.0 < self.next_alphas[index] <= 1.0:
            raise ValueError("replay alpha and next_alpha must lie in (0,1]")
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        """Sample one vectorized batch without Python transition loops."""

        if batch_size <= 0 or batch_size > self.size:
            raise ValueError("batch_size must be positive and no greater than replay size")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return ReplayBatch(
            states=self.states[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_states=self.next_states[indices],
            alphas=self.alphas[indices],
            next_alphas=self.next_alphas[indices],
            dones=self.dones[indices],
            risks=self.risks[indices],
            innovations=self.innovations[indices],
            base_threats=self.base_threats[indices],
            innovation_threats=self.innovation_threats[indices],
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize only initialized replay rows plus RNG state."""

        fields = (
            "states",
            "actions",
            "rewards",
            "next_states",
            "alphas",
            "next_alphas",
            "dones",
            "risks",
            "innovations",
            "base_threats",
            "innovation_threats",
        )
        return {
            "version": self.version,
            "capacity": self.capacity,
            "state_dimension": self.state_dimension,
            "position": self.position,
            "size": self.size,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "arrays": {name: getattr(self, name)[: self.size].copy() for name in fields},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore compatible replay data or raise a clear schema error."""

        if state.get("version") != REPLAY_VERSION:
            raise ValueError("incompatible TMI replay version")
        if int(state["state_dimension"]) != self.state_dimension:
            raise ValueError("replay state dimension is incompatible")
        size = int(state["size"])
        if size > self.capacity:
            raise ValueError("saved replay does not fit configured capacity")
        arrays = state["arrays"]
        for name, values in arrays.items():
            getattr(self, name)[:size] = values
        self.size = size
        self.position = int(state["position"]) % self.capacity
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
