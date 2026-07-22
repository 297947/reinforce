"""Oracle truth is gated and absent from normal observation/replay contracts."""

from __future__ import annotations

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.evaluation.oracle import OracleSnapshotProvider, apply_oracle_beliefs
from acbr_siqn.evaluation.scenario_suite import CanonicalScenarioSuite
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE7_CONFIG


def test_normal_evaluation_cannot_read_oracle_modes() -> None:
    config = load_config(PHASE7_CONFIG)
    suite = CanonicalScenarioSuite(config)
    normal_config = suite.build_config(suite.get("head_on"), 71, oracle=False)
    env = ACBREnv(normal_config, seed=72)
    observation, _ = env.reset(seed=72)
    assert not hasattr(observation, "true_modes")
    try:
        OracleSnapshotProvider(env).snapshot()
    except PermissionError as exc:
        assert "unavailable" in str(exc)
    else:
        raise AssertionError("normal evaluation received oracle target modes")


def test_oracle_mode_reports_true_modes_and_switch_steps_only_when_enabled() -> None:
    config = load_config(PHASE7_CONFIG)
    config["evaluation"]["oracle"] = True
    config["target_vessels"]["vessels"] = [
        item
        for item in config["target_vessels"]["vessels"]
        if item["id"] == "train_switch"
    ]
    env = ACBREnv(config, seed=71)
    observation, _ = env.reset(seed=71)
    provider = OracleSnapshotProvider(env)
    initial = provider.snapshot()
    assert len(initial) == 1
    oracle_observation = apply_oracle_beliefs(observation, initial)
    probabilities = tuple(
        oracle_observation.belief_summaries[0].mode_probabilities.values()
    )
    assert sum(value == 1.0 for value in probabilities) == 1
    assert oracle_observation.belief_summaries[0].mode_entropy == 0.0
    switched = False
    for _ in range(3):
        env.step(env.action_space.neutral_index)
        snapshot = provider.snapshot()
        switched = switched or snapshot[0].switch_occurred
    assert switched
    assert snapshot[0].last_switch_step is not None
