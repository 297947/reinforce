from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from acbr_siqn.environment.contracts import EncounterObservation
from acbr_siqn.environment.target_behaviors import (
    BehaviorContext,
    SingleManeuverBehavior,
)
from tmi_iqn.agent import TMIQNAgent
from tmi_iqn.config import load_config, validate_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.config import make_environment_config
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.risk import TMIRiskTracker
from tmi_iqn.training_scenarios import (
    TrainingScenarioGenerator,
    apply_training_scenario,
    validate_training_scenario,
)


ROOT = Path(__file__).resolve().parents[1]


def settings():
    return load_config(ROOT / "configs" / "smoke_test.yaml")


def test_encounter_one_hot_is_the_only_changed_target_region():
    config = settings()
    env = TMIEnv(make_environment_config(config), seed=7)
    observation, _ = env.reset(seed=7)
    vectorizer = SceneVectorizer(config)
    original = vectorizer.encode(observation)
    encounter = observation.encounters[0]
    replacement = "CLEAR" if encounter.encounter != "CLEAR" else "HEAD_ON_RISK"
    changed = replace(
        observation,
        encounters=(
            EncounterObservation(encounter.target_id, replacement, encounter.dcpa, encounter.tcpa),
            *observation.encounters[1:],
        ),
    )
    altered = vectorizer.encode(changed)
    difference = np.flatnonzero(original != altered)
    slot = vectorizer.target_feature_slice(0)
    encounter_slice = vectorizer.encounter_feature_slice
    expected_region = set(
        range(slot.start + encounter_slice.start, slot.start + encounter_slice.stop)
    )
    assert set(difference) <= expected_region
    assert len(difference) == 2


def test_padding_has_zero_encounter_vector_and_zero_mask():
    config = settings()
    env = TMIEnv(make_environment_config(config), seed=7)
    observation, _ = env.reset(seed=7)
    vectorizer = SceneVectorizer(config)
    encoded = vectorizer.encode(observation)
    padded_index = len(observation.targets)
    slot = encoded[vectorizer.target_feature_slice(padded_index)]
    assert np.array_equal(slot[vectorizer.encounter_feature_slice], np.zeros(vectorizer.ENCOUNTER_FEATURES))
    assert slot[-1] == 0.0


def test_derived_state_dimension_matches_every_policy_input():
    config = settings()
    env = TMIEnv(make_environment_config(config), seed=3)
    vectorizer = SceneVectorizer(config)
    agent = TMIQNAgent(config, vectorizer.state_dimension, env.action_size)
    assert vectorizer.state_dimension == 162
    assert agent.online.state_dimension == vectorizer.state_dimension


@pytest.mark.parametrize("rho", [0.0, 1.0, -0.1, 1.1])
def test_rho_must_be_strictly_inside_unit_interval(rho: float):
    config = settings()
    config["rho"] = rho
    with pytest.raises(ValueError, match="strictly"):
        validate_config(config)


def test_single_maneuver_has_pretrend_active_window_and_then_holds():
    behavior = SingleManeuverBehavior(
        0.3,
        0.4,
        trigger_step=6,
        duration_steps=2,
        acceleration_fraction=1.0,
        yaw_rate_fraction=-0.5,
    )
    context = BehaviorContext(
        0, (0.0, 0.0), (1.0, 0.0), 0.0, 1.0,
        (5.0, 0.0), (1.0, 0.0), 0.0,
    )
    assert behavior.command(context).acceleration == 0.0
    active = behavior.command(replace(context, step_index=6))
    assert active.acceleration == pytest.approx(0.3)
    assert active.yaw_rate == pytest.approx(-0.2)
    assert behavior.command(replace(context, step_index=7)) == active
    assert behavior.command(replace(context, step_index=8)).acceleration == 0.0


def test_dangerous_training_scenario_triggers_after_ema_pretrend():
    config = settings()
    config["scenario_distribution"]["families"] = {"dangerous_turn": 1.0}
    generator = TrainingScenarioGenerator(config, 91)
    generator.manifest_by_stage.clear()
    environment_config = make_environment_config(config)
    for attempt in range(20):
        scenario = generator.sample(60000)
        scenario, validation = validate_training_scenario(
            environment_config, scenario, config, seed=92 + attempt
        )
        if validation.potential_conflict and validation.solvable:
            break
    else:
        pytest.fail("could not sample a validated dangerous-turn scenario")
    assert validation.potential_conflict
    assert validation.solvable
    assert validation.pretrend_steps >= config["scenario_validation"]["minimum_pretrend_steps"]
    env = TMIEnv(apply_training_scenario(environment_config, scenario), seed=92)
    tracker = TMIRiskTracker(config)
    observation, _ = env.reset(seed=92)
    tracker.evaluate(observation)
    trigger = scenario.metadata.maneuver_trigger_step
    assert trigger is not None
    before_velocity = None
    after_velocity = None
    at_trigger = None
    for step in range(trigger + 1):
        if step == trigger:
            before_velocity = env.targets[0].ground_velocity(env.current).copy()
        result = env.step(12)
        at_trigger = tracker.evaluate(result.observation)
        if step == trigger:
            after_velocity = env.targets[0].ground_velocity(env.current).copy()
    assert not np.allclose(before_velocity, after_velocity)
    assert not at_trigger.targets[0].first_observation
    assert scenario.targets[0]["behavior"] == "SINGLE_MANEUVER"
