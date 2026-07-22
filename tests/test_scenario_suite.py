"""Canonical scenario and mechanism-level unseen-family split tests."""

from __future__ import annotations

from acbr_siqn.evaluation.scenario_suite import CanonicalScenarioSuite
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE7_CONFIG


def test_required_canonical_scenarios_and_partitions_exist() -> None:
    suite = CanonicalScenarioSuite(load_config(PHASE7_CONFIG))
    required = {
        "head_on",
        "starboard_crossing",
        "port_crossing",
        "overtaking",
        "delayed_maneuver",
        "non_compliance",
    }
    assert required.issubset({item.scenario_id for item in suite.definitions})
    assert suite.get("non_compliance").partition == "validation"
    assert suite.get("unseen_maneuver").partition == "test_unseen"
    assert set(suite.family_split.train).isdisjoint(suite.family_split.test_unseen)


def test_scenario_config_build_is_deterministic_and_oracle_explicit() -> None:
    suite = CanonicalScenarioSuite(load_config(PHASE7_CONFIG))
    definition = suite.get("head_on")
    first = suite.build_config(definition, seed=71, oracle=False)
    second = suite.build_config(definition, seed=71, oracle=False)
    assert first == second
    assert first["evaluation"]["oracle"] is False
    oracle = suite.build_config(definition, seed=71, oracle=True)
    assert oracle["evaluation"]["oracle"] is True
    assert oracle["training"]["seed"] == 72
