"""Complete Phase 7 CPU collection, update, checkpoint, and evaluation smoke."""

from __future__ import annotations

import numpy as np
import torch

from acbr_siqn.evaluation.evaluator import ScenarioEvaluator
from acbr_siqn.training.phase7_runner import Phase7TrainingRunner
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE7_CONFIG


def test_phase7_training_checkpoint_and_deterministic_suite_run_on_cpu(tmp_path) -> None:
    config = load_config(PHASE7_CONFIG)
    runner = Phase7TrainingRunner(config, device="cpu")
    training = runner.smoke()
    assert training.environment_steps == config["training"]["smoke_collection_steps"]
    assert training.replay_size >= config["training"]["batch_size"]
    assert training.update_count == 1
    assert np.isfinite([training.task_loss, training.safety_loss]).all()
    assert all(
        torch.isfinite(parameter).all()
        for parameter in runner.trainer.policy.parameters()
    )

    with torch.no_grad():
        next(runner.action_conditioned_model.parameters()).add_(0.01)
    checkpoint = tmp_path / "phase7.pt"
    checkpoint_id = runner.save(checkpoint)
    expected_replay_actions = [
        transition.action for transition in runner.replay.sample()
    ]
    restored = Phase7TrainingRunner(config, device="cpu")
    metadata = restored.load(checkpoint)
    assert metadata["checkpoint_id"] == checkpoint_id
    assert metadata["training_state"]["resume_at_episode_boundary"] is True
    assert restored.environment is not None
    assert restored.environment.episode_step == 0
    assert restored.environment_steps == runner.environment_steps
    assert restored.trainer.training_step == runner.trainer.training_step
    assert len(restored.replay) == len(runner.replay)
    assert [
        transition.action for transition in restored.replay.sample()
    ] == expected_replay_actions
    for left, right in zip(
        runner.action_conditioned_model.parameters(),
        restored.action_conditioned_model.parameters(),
    ):
        assert torch.equal(left, right)

    evaluator = ScenarioEvaluator(
        config,
        restored.trainer.policy,
        restored.tensorizer,
        checkpoint_id=checkpoint_id,
        action_conditioned_model=restored.action_conditioned_model,
        device="cpu",
    )
    normal = evaluator.evaluate(
        [evaluator.suite.get("head_on")], [71], oracle=False
    )
    oracle = evaluator.evaluate(
        [evaluator.suite.get("head_on")], [71], oracle=True
    )
    assert normal.episode_count == 1
    assert normal.episodes[0].episode_steps == 4.0
    assert normal.checkpoint_id == checkpoint_id
    assert "collision/collision_rate" in normal.summaries
    assert "navigation/return" in normal.summaries
    assert "colregs/mean_violation_score" in normal.summaries
    assert "computation/mean_decision_time_ms" in normal.summaries
    assert "trajectory/ade" in normal.summaries
    assert "belief/brier" not in normal.summaries
    assert "belief/brier" in oracle.summaries
    assert "switch/recall" in oracle.summaries


def test_phase7_checkpoint_restores_an_in_progress_episode_exactly(tmp_path) -> None:
    config = load_config(PHASE7_CONFIG)
    uninterrupted = Phase7TrainingRunner(config, device="cpu")
    uninterrupted.collect_steps(1, epsilon=0.0)
    checkpoint = tmp_path / "mid_episode.pt"
    uninterrupted.save(checkpoint)
    assert uninterrupted.environment is not None
    assert uninterrupted.environment.episode_step == 1
    uninterrupted.collect_steps(1, epsilon=0.0)
    expected = uninterrupted.replay.state_dict()["transitions"][-1]

    restored = Phase7TrainingRunner(config, device="cpu")
    metadata = restored.load(checkpoint)
    assert metadata["training_state"]["resume_at_episode_boundary"] is False
    assert restored.environment is not None
    assert restored.environment.episode_step == 1
    restored.collect_steps(1, epsilon=0.0)
    actual = restored.replay.state_dict()["transitions"][-1]
    assert actual.action == expected.action
    assert actual.navigation_reward == expected.navigation_reward
    assert actual.actual_safety_cost == expected.actual_safety_cost
    assert actual.terminated == expected.terminated
    assert actual.truncated == expected.truncated
    assert actual.next_observation == expected.next_observation
