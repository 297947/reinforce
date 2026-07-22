"""Exact-budget Phase 7 automatic experiment-runner tests."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch

import acbr_siqn.training.experiment_runner as experiment_module
from acbr_siqn.training.experiment_runner import Phase7ExperimentRunner
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE7_EXPERIMENT_CONFIG, PHASE7_RESEARCH_CONFIG


def test_experiment_budget_checkpoint_evaluation_and_resume_are_exact(tmp_path) -> None:
    config = load_config(PHASE7_EXPERIMENT_CONFIG)
    partial = Phase7ExperimentRunner(config, tmp_path, device="cpu").run(
        stop_environment_steps=3
    )
    assert partial.environment_steps == 3
    assert partial.completed_budget is False

    resumed = Phase7ExperimentRunner(config, tmp_path, device="cpu").run(
        resume_checkpoint=partial.final_checkpoint_path
    )
    assert resumed.environment_steps == 8
    assert resumed.completed_budget is True
    assert resumed.evaluation_count == 2
    assert resumed.optimizer_steps == 6
    manifest = json.loads((tmp_path / "manifest.json").read_text("utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["actual_environment_steps"] == 8
    assert manifest["observation_feature_schema_version"] == 2
    assert all(item["oracle"] is False for item in manifest["evaluations"])
    assert len((tmp_path / config["logging"]["event_log"]).read_text().splitlines()) > 0
    with pytest.raises(ValueError, match="not the latest state"):
        Phase7ExperimentRunner(config, tmp_path, device="cpu").run(
            resume_checkpoint=partial.final_checkpoint_path
        )


def test_periodic_evaluation_restores_rng_and_module_modes(tmp_path, monkeypatch) -> None:
    config = load_config(PHASE7_EXPERIMENT_CONFIG)
    orchestrator = Phase7ExperimentRunner(config, tmp_path, device="cpu")
    orchestrator._prepare_output(None)
    checkpoint = orchestrator._ensure_checkpoint("test")

    class DummySuite:
        def select(self, scenario_ids):
            return tuple(type("Scenario", (), {"scenario_id": item})() for item in scenario_ids)

    class DummyReport:
        episode_count = 1

        def save_json(self, path):
            path.write_text("{}", encoding="utf-8")

    class DummyEvaluator:
        def __init__(self, *args, **kwargs):
            self.suite = DummySuite()

        def evaluate(self, definitions, seeds, oracle=False):
            random.random()
            np.random.random()
            torch.rand(1)
            orchestrator.runner.rng.random()
            orchestrator.runner.trainer.rng.random()
            orchestrator.runner.trainer.policy.train()
            orchestrator.runner.trainer.target_policy.eval()
            orchestrator.runner.action_conditioned_model.train()
            return DummyReport()

    monkeypatch.setattr(experiment_module, "ScenarioEvaluator", DummyEvaluator)
    before = orchestrator._rng_snapshot()
    orchestrator._evaluate(checkpoint)
    after = orchestrator._rng_snapshot()
    assert before["python"] == after["python"]
    assert before["numpy"][0] == after["numpy"][0]
    assert np.array_equal(before["numpy"][1], after["numpy"][1])
    assert before["numpy"][2:] == after["numpy"][2:]
    assert torch.equal(before["torch"], after["torch"])
    assert before["runner"] == after["runner"]
    assert before["trainer"] == after["trainer"]
    assert before["policy_training"] == after["policy_training"]
    assert before["target_policy_training"] == after["target_policy_training"]
    assert before["residual_training"] == after["residual_training"]


def test_research_template_requires_explicit_residual_artifact(tmp_path) -> None:
    config = load_config(PHASE7_RESEARCH_CONFIG)
    orchestrator = Phase7ExperimentRunner(config, tmp_path, device="cpu")
    try:
        orchestrator.run(stop_environment_steps=0)
    except ValueError as error:
        assert "requires an explicitly trained" in str(error)
    else:
        raise AssertionError("research run accepted random residual weights")
