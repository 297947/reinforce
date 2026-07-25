"""Vectorized threat-directed motion-innovation risk with target-ID EMA state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from acbr_siqn.environment.contracts import SceneObservation


@dataclass(frozen=True)
class TargetRisk:
    """All formula terms for one target at one observation."""

    target_id: str
    distance: float
    q: float
    q_hat: float
    omega: float
    omega_hat: float
    m_q: float
    m_omega: float
    m: float
    g_d: float
    g_q: float
    g_omega: float
    c: float
    h: float
    risk: float
    first_observation: bool


@dataclass(frozen=True)
class RiskSnapshot:
    """Per-target diagnostics and max-aggregated state risk."""

    targets: tuple[TargetRisk, ...]
    risk: float
    alpha: float

    @property
    def mean_m(self) -> float:
        return float(np.mean([item.m for item in self.targets])) if self.targets else 0.0

    @property
    def mean_c(self) -> float:
        return float(np.mean([item.c for item in self.targets])) if self.targets else 0.0

    @property
    def mean_h(self) -> float:
        return float(np.mean([item.h for item in self.targets])) if self.targets else 0.0

    @property
    def mean_m_q(self) -> float:
        return float(np.mean([item.m_q for item in self.targets])) if self.targets else 0.0

    @property
    def mean_m_omega(self) -> float:
        return float(np.mean([item.m_omega for item in self.targets])) if self.targets else 0.0


class TMIRiskTracker:
    """Maintain world-frame velocity EMA by entity ID and evaluate TMI risk."""

    def __init__(self, config: dict[str, Any], epsilon: float = 1e-8):
        self.rho = float(config["rho"])
        self.q0 = float(config["q0"])
        self.omega0 = float(config["omega0"])
        self.lambda_omega = float(config["lambda_omega"])
        self.lambda_m = float(config["lambda_m"])
        self.d_safe = float(config["d_safe"])
        self.d_activate = float(config["d_activate"])
        self.q_activate = float(config["q_activate"])
        self.omega_activate = float(config["omega_activate"])
        self.alpha_min = float(config["alpha_min"])
        self.eta = float(config["eta"])
        self.variant = str(config.get("risk_variant", "tmi"))
        self.fixed_alpha = float(config.get("fixed_alpha", 1.0))
        self.epsilon = float(epsilon)
        self._ema: dict[str, np.ndarray] = {}
        self._last: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        """Forget all per-target history at an environment reset."""

        self._ema.clear()
        self._last.clear()

    @staticmethod
    def _body_to_world(vectors: np.ndarray, heading: float) -> np.ndarray:
        cosine = np.float32(np.cos(heading))
        sine = np.float32(np.sin(heading))
        rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)
        return vectors @ rotation.T

    def evaluate(self, observation: SceneObservation, commit: bool = True) -> RiskSnapshot:
        """Compute with pre-update trends, then atomically commit current velocities."""

        targets = observation.targets
        active_ids = {target.target_id for target in targets}
        if not targets:
            if commit:
                self._drop_missing(active_ids)
            return RiskSnapshot((), 0.0, 1.0)

        heading = float(observation.ownship[2])
        own_velocity = np.asarray(observation.ownship[4:6], dtype=np.float32)
        relative_positions_body = np.asarray(
            [target.relative_position for target in targets], dtype=np.float32
        )
        relative_velocities_body = np.asarray(
            [target.relative_velocity for target in targets], dtype=np.float32
        )
        relative_positions = self._body_to_world(relative_positions_body, heading)
        relative_velocities = self._body_to_world(relative_velocities_body, heading)
        target_velocities = relative_velocities + own_velocity[None, :]

        first = np.asarray(
            [target.target_id not in self._ema for target in targets], dtype=bool
        )
        trends = np.stack(
            [
                target_velocities[index]
                if first[index]
                else (
                    self._last[target.target_id]
                    if self.variant == "adjacent_difference"
                    else self._ema[target.target_id]
                )
                for index, target in enumerate(targets)
            ],
            axis=0,
        ).astype(np.float32, copy=False)

        distance = np.linalg.norm(relative_positions, axis=1)
        direction = relative_positions / (distance[:, None] + self.epsilon)
        trend_relative_velocity = trends - own_velocity[None, :]
        q = -np.sum(direction * relative_velocities, axis=1)
        q_hat = -np.sum(direction * trend_relative_velocity, axis=1)
        denominator = distance * distance + self.epsilon
        omega = (
            relative_positions[:, 0] * relative_velocities[:, 1]
            - relative_positions[:, 1] * relative_velocities[:, 0]
        ) / denominator
        omega_hat = (
            relative_positions[:, 0] * trend_relative_velocity[:, 1]
            - relative_positions[:, 1] * trend_relative_velocity[:, 0]
        ) / denominator

        m_q = np.maximum((q - q_hat) / self.q0, 0.0)
        m_omega = np.maximum((np.abs(omega_hat) - np.abs(omega)) / self.omega0, 0.0)
        if self.variant == "speed_magnitude":
            raw = np.linalg.norm(target_velocities - trends, axis=1) / self.q0
        elif self.variant == "closing_only":
            raw = m_q
        elif self.variant == "los_only":
            raw = self.lambda_omega * m_omega
        else:
            raw = m_q + self.lambda_omega * m_omega
        m = -np.expm1(-raw)
        m[first] = 0.0
        if self.variant == "no_innovation":
            m.fill(0.0)
            m_q.fill(0.0)
            m_omega.fill(0.0)

        g_d = np.clip(
            (self.d_activate - distance) / (self.d_activate - self.d_safe),
            0.0,
            1.0,
        )
        g_q = np.clip(q / self.q_activate, 0.0, 1.0)
        g_omega = np.exp(-np.abs(omega) / self.omega_activate)
        c = g_d * g_q * g_omega
        h = self.lambda_m * g_d * g_q * m
        per_target_risk = np.clip(1.0 - (1.0 - c) * (1.0 - h), 0.0, 1.0)

        if self.variant == "risk_neutral":
            per_target_risk.fill(0.0)
        elif self.variant == "distance":
            per_target_risk = g_d
        elif self.variant == "los":
            per_target_risk = c
        risk = float(np.max(per_target_risk, initial=0.0))
        if self.variant == "fixed":
            alpha = self.fixed_alpha
        else:
            alpha = 1.0 - (1.0 - self.alpha_min) * risk**self.eta
        alpha = float(np.clip(alpha, self.alpha_min, 1.0))

        records = tuple(
            TargetRisk(
                target_id=target.target_id,
                distance=float(distance[index]),
                q=float(q[index]),
                q_hat=float(q_hat[index]),
                omega=float(omega[index]),
                omega_hat=float(omega_hat[index]),
                m_q=float(m_q[index]),
                m_omega=float(m_omega[index]),
                m=float(m[index]),
                g_d=float(g_d[index]),
                g_q=float(g_q[index]),
                g_omega=float(g_omega[index]),
                c=float(c[index]),
                h=float(h[index]),
                risk=float(per_target_risk[index]),
                first_observation=bool(first[index]),
            )
            for index, target in enumerate(targets)
        )
        if commit:
            self._commit(targets, target_velocities, active_ids)
        return RiskSnapshot(records, risk, alpha)

    def _drop_missing(self, active_ids: set[str]) -> None:
        for target_id in set(self._ema).difference(active_ids):
            del self._ema[target_id]
            self._last.pop(target_id, None)

    def _commit(
        self,
        targets: tuple,
        target_velocities: np.ndarray,
        active_ids: set[str],
    ) -> None:
        self._drop_missing(active_ids)
        for index, target in enumerate(targets):
            current = target_velocities[index].astype(np.float32, copy=True)
            if target.target_id in self._ema:
                previous = self._ema[target.target_id]
                self._ema[target.target_id] = (
                    self.rho * previous + (1.0 - self.rho) * current
                ).astype(np.float32, copy=False)
            else:
                self._ema[target.target_id] = current
            self._last[target.target_id] = current

    def state_dict(self) -> dict[str, Any]:
        """Return history state for deterministic checkpointing."""

        return {
            "ema": {key: value.copy() for key, value in self._ema.items()},
            "last": {key: value.copy() for key, value in self._last.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore validated target history."""

        self._ema = {
            str(key): np.asarray(value, dtype=np.float32).reshape(2).copy()
            for key, value in dict(state.get("ema", {})).items()
        }
        self._last = {
            str(key): np.asarray(value, dtype=np.float32).reshape(2).copy()
            for key, value in dict(state.get("last", {})).items()
        }
