"""Duration-aware base and Phase 6 action-conditioned mode prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
    CandidateEncounterFeatures,
)
from acbr_siqn.belief.duration_model import DurationAwareTransitionModel
from acbr_siqn.belief.mode_definitions import ALL_MODES, ManeuverBelief


@dataclass(frozen=True)
class ModeSequenceSamples:
    """Integer mode indices with shape `(samples, horizon_steps)`."""

    mode_indices: np.ndarray

    @property
    def sample_count(self) -> int:
        return int(self.mode_indices.shape[0])

    @property
    def horizon_steps(self) -> int:
        return int(self.mode_indices.shape[1])


def _categorical_from_uniform(
    probabilities: np.ndarray, uniform: np.ndarray
) -> np.ndarray:
    """Sample categorical rows using explicit uniforms for CRN control."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    uniform = np.asarray(uniform, dtype=np.float64)
    if probabilities.ndim != 2 or uniform.shape != (probabilities.shape[0],):
        raise ValueError("categorical probabilities/uniform shapes are incompatible")
    if np.any(uniform < 0.0) or np.any(uniform >= 1.0):
        raise ValueError("categorical uniforms must lie in [0, 1)")
    cumulative = np.cumsum(probabilities, axis=1)
    cumulative[:, -1] = 1.0
    return np.sum(uniform[:, None] >= cumulative, axis=1).astype(np.int64)


class FutureModePredictor:
    """Sample future modes from the base or bounded action-conditioned model."""

    def __init__(
        self,
        belief_config: dict[str, Any],
        action_conditioned_model: ActionConditionedTransitionResidual | None = None,
    ):
        self.action_conditioned = bool(
            belief_config.get("action_conditioned_transition", False)
        )
        self.transition_model = DurationAwareTransitionModel(
            belief_config["transition"]
        )
        if self.action_conditioned:
            self.action_conditioned_model = (
                action_conditioned_model
                if action_conditioned_model is not None
                else ActionConditionedTransitionResidual(
                    belief_config["action_conditioned_residual"]
                )
            )
        elif action_conditioned_model is not None:
            raise ValueError(
                "an action-conditioned model cannot be supplied when the switch is false"
            )
        else:
            self.action_conditioned_model = None

    def matrix(
        self,
        mode_durations: np.ndarray,
        candidate_features: CandidateEncounterFeatures | None = None,
    ) -> np.ndarray:
        """Return the configured base or conditioned transition matrix."""

        base = self.transition_model.matrix(mode_durations)
        if not self.action_conditioned:
            return base
        if candidate_features is None or self.action_conditioned_model is None:
            raise ValueError(
                "candidate encounter features are required when action conditioning is enabled"
            )
        return self.action_conditioned_model.transition_matrix(
            base, candidate_features
        )

    def _transition_cache(
        self,
        belief: ManeuverBelief,
        horizon_steps: int,
        candidate_features: CandidateEncounterFeatures
        | Sequence[CandidateEncounterFeatures]
        | None,
    ) -> dict[tuple[int, tuple[float, ...]], np.ndarray]:
        """Precompute every step/duration matrix in one residual-network batch."""

        possible_durations = set(range(1, horizon_steps + 1))
        possible_durations.update(
            range(
                int(belief.mode_duration),
                int(belief.mode_duration) + horizon_steps,
            )
        )
        duration_keys: list[tuple[float, ...]] = []
        duration_bases: list[np.ndarray] = []
        for source_index in range(len(ALL_MODES)):
            for duration in sorted(possible_durations):
                mode_durations = np.ones(len(ALL_MODES), dtype=np.float64)
                mode_durations[source_index] = float(duration)
                key = tuple(float(item) for item in mode_durations)
                if key not in duration_keys:
                    duration_keys.append(key)
                    duration_bases.append(
                        self.transition_model.matrix(mode_durations)
                    )
        if not self.action_conditioned:
            return {
                (step, key): base
                for step in range(1, horizon_steps)
                for key, base in zip(duration_keys, duration_bases)
            }
        if candidate_features is None or self.action_conditioned_model is None:
            raise ValueError(
                "candidate encounter features are required when action conditioning is enabled"
            )
        if isinstance(candidate_features, CandidateEncounterFeatures):
            feature_sequence = (candidate_features,) * horizon_steps
        else:
            feature_sequence = tuple(candidate_features)
        if len(feature_sequence) != horizon_steps:
            raise ValueError(
                "candidate feature sequence must match the prediction horizon"
            )
        if any(
            item.target_id != feature_sequence[0].target_id
            for item in feature_sequence
        ):
            raise ValueError("candidate feature sequence target ids must match")
        cache_keys = [
            (step, key)
            for step in range(1, horizon_steps)
            for key in duration_keys
        ]
        bases = [
            base
            for _step in range(1, horizon_steps)
            for base in duration_bases
        ]
        features = [
            feature_sequence[step]
            for step in range(1, horizon_steps)
            for _key in duration_keys
        ]
        if not cache_keys:
            return {}
        model = self.action_conditioned_model
        device = next(model.parameters()).device
        encoded = model.encode_features(features, device=device)
        base_tensor = torch.as_tensor(
            np.stack(bases), dtype=torch.float32, device=device
        )
        with torch.no_grad():
            probabilities, _ = model(encoded, base_tensor)
        matrices = probabilities.cpu().numpy().astype(np.float64)
        return {
            key: matrix for key, matrix in zip(cache_keys, matrices)
        }

    def sample_sequences(
        self,
        belief: ManeuverBelief,
        sample_count: int,
        horizon_steps: int,
        rng: np.random.Generator | None = None,
        initial_uniforms: np.ndarray | None = None,
        transition_uniforms: np.ndarray | None = None,
        candidate_features: CandidateEncounterFeatures
        | Sequence[CandidateEncounterFeatures]
        | None = None,
    ) -> ModeSequenceSamples:
        """Sample current-to-future sequences with duration-dependent switching."""

        if sample_count <= 0 or horizon_steps <= 0:
            raise ValueError("sample_count and horizon_steps must be positive")
        generator = np.random.default_rng() if rng is None else rng
        if initial_uniforms is None:
            initial_uniforms = generator.random(sample_count)
        if transition_uniforms is None:
            transition_uniforms = generator.random(
                (sample_count, max(0, horizon_steps - 1))
            )
        initial_uniforms = np.asarray(initial_uniforms, dtype=np.float64)
        transition_uniforms = np.asarray(transition_uniforms, dtype=np.float64)
        if initial_uniforms.shape != (sample_count,):
            raise ValueError("initial_uniforms must have shape (sample_count,)")
        if transition_uniforms.shape != (
            sample_count,
            max(0, horizon_steps - 1),
        ):
            raise ValueError(
                "transition_uniforms must have shape (sample_count, horizon_steps-1)"
            )

        initial_probabilities = np.asarray(
            [belief.mode_probabilities[mode] for mode in ALL_MODES],
            dtype=np.float64,
        )
        repeated = np.repeat(initial_probabilities[None, :], sample_count, axis=0)
        sequences = np.empty((sample_count, horizon_steps), dtype=np.int64)
        sequences[:, 0] = _categorical_from_uniform(repeated, initial_uniforms)
        durations = np.ones(sample_count, dtype=np.float64)
        dominant_index = int(np.argmax(initial_probabilities))
        durations[sequences[:, 0] == dominant_index] = float(belief.mode_duration)
        transition_cache = self._transition_cache(
            belief, horizon_steps, candidate_features
        )

        for step in range(1, horizon_steps):
            row_probabilities = np.empty(
                (sample_count, len(ALL_MODES)), dtype=np.float64
            )
            for sample_index in range(sample_count):
                current_mode = int(sequences[sample_index, step - 1])
                mode_durations = np.ones(len(ALL_MODES), dtype=np.float64)
                mode_durations[current_mode] = durations[sample_index]
                cache_key = tuple(float(item) for item in mode_durations)
                transition = transition_cache[(step, cache_key)]
                row_probabilities[sample_index] = transition[current_mode]
            next_modes = _categorical_from_uniform(
                row_probabilities, transition_uniforms[:, step - 1]
            )
            durations = np.where(
                next_modes == sequences[:, step - 1], durations + 1.0, 1.0
            )
            sequences[:, step] = next_modes

        if not np.isfinite(sequences).all():
            raise FloatingPointError("future mode samples are not finite")
        return ModeSequenceSamples(sequences)
