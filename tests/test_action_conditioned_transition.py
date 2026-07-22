"""Bounded Phase 6 transition residual, ablation, and training tests."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
)
from acbr_siqn.belief.future_mode_predictor import FutureModePredictor
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.risk.candidate_features import CandidateEncounterFeatureBuilder
from acbr_siqn.risk.candidate_rollout import CandidateOwnshipRollout
from acbr_siqn.utils.config import load_config, validate_phase6_config
from tests.conftest import PHASE6_CONFIG


def _scene_and_features():
    config = load_config(PHASE6_CONFIG)
    env = ACBREnv(config, seed=61)
    observation, _ = env.reset(seed=61)
    trajectories = CandidateOwnshipRollout(config).rollout_all(observation)
    builder = CandidateEncounterFeatureBuilder(config)
    port = builder.build(observation, trajectories[0])["target_0"]
    starboard = builder.build(observation, trajectories[4])["target_0"]
    return config, observation, port, starboard


def _make_feature_sensitive(model: ActionConditionedTransitionResidual) -> None:
    first = model.network[0]
    final = model.network[-1]
    assert isinstance(first, torch.nn.Linear)
    assert isinstance(final, torch.nn.Linear)
    with torch.no_grad():
        first.weight.zero_()
        first.bias.zero_()
        final.weight.zero_()
        final.bias.zero_()
        first.weight[0, 4] = 1.0
        first.bias[0] = 1.0
        final.weight[0, 0] = 10.0


def test_required_candidate_features_are_finite_and_action_specific() -> None:
    config, _, port, starboard = _scene_and_features()
    model = ActionConditionedTransitionResidual(
        config["belief"]["action_conditioned_residual"]
    )
    encoded = model.encode_features([port, starboard])
    assert encoded.shape == (2, 19)
    assert torch.isfinite(encoded).all()
    assert port.target_id == "target_0"
    assert port.predicted_dcpa >= 0.0
    assert port.predicted_tcpa >= 0.0
    assert port.encounter_type is not None
    assert port.responsibility is not None
    assert port.phase is not None
    assert port.ownship_yaw_rate_command > starboard.ownship_yaw_rate_command
    assert not torch.equal(encoded[0], encoded[1])


def test_f08_candidate_features_are_recomputed_at_every_prediction_step() -> None:
    config = load_config(PHASE6_CONFIG)
    env = ACBREnv(config, seed=61)
    observation, _ = env.reset(seed=61)
    trajectories = CandidateOwnshipRollout(config).rollout_all(observation)
    builder = CandidateEncounterFeatureBuilder(config)
    port = builder.build_sequence(observation, trajectories[0])["target_0"]
    starboard = builder.build_sequence(observation, trajectories[4])["target_0"]
    horizon = int(config["prediction"]["horizon_steps"])

    assert len(port) == horizon
    assert len(starboard) == horizon
    assert all(item.target_id == "target_0" for item in port)
    assert all(item.ownship_yaw_rate_command > 0.0 for item in port)
    assert all(item.ownship_yaw_rate_command < 0.0 for item in starboard)
    port_geometry = np.asarray(
        [
            (item.predicted_dcpa, item.predicted_tcpa, item.relative_bearing)
            for item in port
        ]
    )
    assert np.isfinite(port_geometry).all()
    assert np.unique(np.round(port_geometry, decimals=8), axis=0).shape[0] > 1
    assert any(left != right for left, right in zip(port, starboard))


def test_f09_c04_supervised_residual_consumes_step_features_and_changes_modes() -> None:
    config = load_config(PHASE6_CONFIG)
    env = ACBREnv(config, seed=61)
    observation, _ = env.reset(seed=61)
    trajectories = CandidateOwnshipRollout(config).rollout_all(observation)
    builder = CandidateEncounterFeatureBuilder(config)
    port = builder.build_sequence(observation, trajectories[0])["target_0"]
    starboard = builder.build_sequence(observation, trajectories[4])["target_0"]
    model = ActionConditionedTransitionResidual(
        config["belief"]["action_conditioned_residual"]
    )
    predictor = FutureModePredictor(
        config["belief"], action_conditioned_model=model
    )
    durations = np.ones(6, dtype=np.float64)
    base = predictor.transition_model.matrix(durations)
    optimizer = torch.optim.Adam(model.parameters(), lr=2.0e-3)
    training_features = model.encode_features([port[0], starboard[0]])
    bases = torch.as_tensor(np.stack([base, base]), dtype=torch.float32)
    source = torch.tensor([0, 0], dtype=torch.long)
    destination = torch.tensor([3, 4], dtype=torch.long)
    for _ in range(20):
        loss = model.supervised_loss(
            training_features, bases, source, destination
        )
        optimizer.zero_grad()
        loss.total.backward()
        optimizer.step()

    port_matrices = np.stack(
        [predictor.matrix(durations, item) for item in port]
    )
    starboard_matrices = np.stack(
        [predictor.matrix(durations, item) for item in starboard]
    )
    assert np.isfinite(port_matrices).all()
    assert np.allclose(port_matrices.sum(axis=2), 1.0, atol=1.0e-7)
    assert not np.allclose(port_matrices, starboard_matrices)

    sample_count = 2048
    initial_uniforms = np.zeros(sample_count, dtype=np.float64)
    transition_uniforms = np.repeat(
        np.linspace(0.0, 1.0, sample_count, endpoint=False)[:, None],
        len(port) - 1,
        axis=1,
    )
    belief = observation.belief_summaries[0]
    port_modes = predictor.sample_sequences(
        belief,
        sample_count,
        len(port),
        initial_uniforms=initial_uniforms,
        transition_uniforms=transition_uniforms,
        candidate_features=port,
    ).mode_indices
    starboard_modes = predictor.sample_sequences(
        belief,
        sample_count,
        len(starboard),
        initial_uniforms=initial_uniforms,
        transition_uniforms=transition_uniforms,
        candidate_features=starboard,
    ).mode_indices
    assert not np.array_equal(port_modes, starboard_modes)


def test_zero_initialized_residual_exactly_recovers_base_transition() -> None:
    config, _, port, _ = _scene_and_features()
    predictor = FutureModePredictor(config["belief"])
    durations = np.ones(6, dtype=np.float64)
    base = predictor.transition_model.matrix(durations)
    conditioned = predictor.matrix(durations, port)
    assert np.allclose(conditioned, base, atol=1.0e-7)


def test_residual_is_bounded_and_can_distinguish_candidate_actions() -> None:
    config, _, port, starboard = _scene_and_features()
    predictor = FutureModePredictor(config["belief"])
    model = predictor.action_conditioned_model
    assert model is not None
    _make_feature_sensitive(model)
    durations = np.ones(6, dtype=np.float64)
    base = predictor.transition_model.matrix(durations)
    features = model.encode_features([port, starboard])
    probabilities, residual = model(
        features,
        torch.as_tensor(base, dtype=torch.float32),
    )
    assert torch.max(torch.abs(residual)) <= model.residual_logit_bound
    assert torch.allclose(
        probabilities.sum(dim=2), torch.ones((2, 6)), atol=1.0e-6
    )
    assert not torch.allclose(probabilities[0], probabilities[1])


def test_disabled_ablation_uses_same_base_for_all_candidate_features() -> None:
    config, _, port, starboard = _scene_and_features()
    ablation = deepcopy(config)
    ablation["belief"]["action_conditioned_transition"] = False
    ablation["belief"]["action_conditioned_residual"]["enabled"] = False
    validate_phase6_config(ablation)
    predictor = FutureModePredictor(ablation["belief"])
    durations = np.ones(6, dtype=np.float64)
    assert predictor.action_conditioned is False
    assert np.array_equal(
        predictor.matrix(durations, port), predictor.matrix(durations, starboard)
    )


def test_regularized_supervised_loss_runs_one_explicit_cpu_step() -> None:
    config, _, port, starboard = _scene_and_features()
    model = ActionConditionedTransitionResidual(
        config["belief"]["action_conditioned_residual"]
    )
    features = model.encode_features([port, starboard])
    base = FutureModePredictor(config["belief"]).transition_model.matrix(
        np.ones(6, dtype=np.float64)
    )
    bases = torch.as_tensor(np.stack([base, base]), dtype=torch.float32)
    source = torch.tensor([0, 0])
    destination = torch.tensor([3, 4])
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    loss = model.supervised_loss(features, bases, source, destination)
    optimizer.zero_grad()
    loss.total.backward()
    optimizer.step()
    assert all(
        torch.isfinite(value)
        for value in (
            loss.total,
            loss.negative_log_likelihood,
            loss.kl_to_base,
            loss.residual_l2,
        )
    )
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters())
    )


def test_phase6_config_rejects_switch_and_residual_mismatch() -> None:
    config = load_config(PHASE6_CONFIG)
    broken = deepcopy(config)
    broken["belief"]["action_conditioned_residual"]["enabled"] = False
    try:
        validate_phase6_config(broken)
    except ValueError as exc:
        assert "must match" in str(exc)
    else:
        raise AssertionError("mismatched Phase 6 ablation flags were accepted")
