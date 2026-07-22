"""Recursive configuration inheritance and research-template validation."""

from __future__ import annotations

import json

import pytest

from acbr_siqn.evaluation.scenario_suite import CanonicalScenarioSuite
from acbr_siqn.utils.config import ConfigError, load_config
from tests.conftest import REPOSITORY_ROOT


RESEARCH_CONFIG = (
    REPOSITORY_ROOT
    / "config"
    / "acbr_siqn"
    / "phase7_research_template.json"
)


def test_research_template_deep_merges_and_returns_resolved_config() -> None:
    config = load_config(RESEARCH_CONFIG)
    assert "extends" not in config
    assert config["mode"] == "acbr_phase7"
    assert config["prediction"]["horizon_steps"] == 24
    assert config["prediction"]["time_step_seconds"] == 0.5
    assert config["training"]["batch_size"] == 64
    assert config["training"]["experiment"]["enabled"] is True
    assert config["training"]["experiment"]["require_residual_artifact"] is True
    assert config["training"]["experiment"]["total_environment_steps"] == 1_000_000
    assert config["observation"]["learned_belief_features"]["enabled"] is True
    assert config["training"]["action_conditioned_data"]["dataset_version"] == 2
    assert config["evaluation"]["scenario_episode_steps_override"] == 240
    suite = CanonicalScenarioSuite(config)
    scenario_config = suite.build_config(suite.get("head_on"), 101)
    assert scenario_config["environment"]["max_episode_steps"] == 240


def test_config_inheritance_cycle_is_rejected(tmp_path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps({"extends": "second.json"}), encoding="utf-8")
    second.write_text(json.dumps({"extends": "first.json"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="cycle"):
        load_config(first)


def test_absolute_config_parent_is_rejected(tmp_path) -> None:
    config = tmp_path / "absolute.json"
    config.write_text(
        json.dumps({"extends": str(RESEARCH_CONFIG.resolve())}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="relative"):
        load_config(config)
