from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from acbr_siqn.environment.contracts import EncounterObservation, SceneObservation
from tmi_iqn.agent import TMIQNAgent
from tmi_iqn.checkpoint import save_checkpoint
from tmi_iqn.config import load_config, make_environment_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.evaluation import ScenarioEvaluator
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.replay import ReplayBuffer
from tmi_iqn.risk import TMIRiskTracker
from tmi_iqn.scenarios import scenario_catalog, select_scenarios
from tmi_iqn.visualization import plot_tmi_mechanism, plot_trajectory


ROOT = Path(__file__).resolve().parents[1]


def settings():
    return load_config(ROOT / "configs" / "smoke_test.yaml")


def test_required_scenario_categories_are_configured():
    catalog = scenario_catalog()
    categories = {item.category for item in catalog}
    assert {
        "conventional",
        "sudden_dangerous",
        "sudden_safe",
        "unseen",
        "far_anomaly",
        "multi_target",
    } <= categories
    assert len(select_scenarios("all")) >= 27
    assert len(select_scenarios("sudden_dangerous")) >= 5


def test_scene_vectorizer_includes_encounter_category_but_excludes_cpa_values():
    config = settings()
    env = TMIEnv(make_environment_config(config), seed=7)
    observation, _ = env.reset(seed=7)
    vectorizer = SceneVectorizer(config)
    cpa_altered = replace(
        observation,
        encounters=tuple(
            EncounterObservation(item.target_id, item.encounter, 9999.0, -9999.0)
            for item in observation.encounters
        ),
    )
    assert np.array_equal(vectorizer.encode(observation), vectorizer.encode(cpa_altered))
    first = observation.encounters[0]
    changed_category = "CLEAR" if first.encounter != "CLEAR" else "HEAD_ON_RISK"
    encounter_altered = replace(
        observation,
        encounters=(
            EncounterObservation(first.target_id, changed_category, first.dcpa, first.tcpa),
            *observation.encounters[1:],
        ),
    )
    assert not np.array_equal(
        vectorizer.encode(observation), vectorizer.encode(encounter_altered)
    )


def test_same_current_state_different_history_changes_tmi_not_state(tmp_path: Path):
    config = settings()
    env = TMIEnv(make_environment_config(config), seed=9)
    vectorizer = SceneVectorizer(config)
    agent = TMIQNAgent(config, vectorizer.state_dimension, env.action_size)
    replay = ReplayBuffer(config["replay_capacity"], vectorizer.state_dimension, 11)
    tracker = TMIRiskTracker(config)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, agent, replay, tracker, config, 0, 0, 0.6, {"reward": -1.0, "success": -1.0, "safety": -1.0})
    evidence = ScenarioEvaluator(checkpoint).aligned_history_evidence()
    assert evidence["same_current_state"]
    assert evidence["stable"]["relative_position"] == evidence["sudden"]["relative_position"]
    assert evidence["stable"]["relative_velocity"] == evidence["sudden"]["relative_velocity"]
    assert evidence["sudden"]["m"] > evidence["stable"]["m"]
    assert evidence["sudden"]["R"] > evidence["stable"]["R"]
    assert evidence["sudden"]["alpha"] < evidence["stable"]["alpha"]


def test_frozen_evaluator_can_apply_explicit_action_constraint_intervention(
    tmp_path: Path,
):
    config = settings()
    env = TMIEnv(make_environment_config(config), seed=9)
    vectorizer = SceneVectorizer(config)
    agent = TMIQNAgent(config, vectorizer.state_dimension, env.action_size)
    replay = ReplayBuffer(config["replay_capacity"], vectorizer.state_dimension, 11)
    tracker = TMIRiskTracker(config)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        agent,
        replay,
        tracker,
        config,
        0,
        0,
        0.6,
        {"reward": -1.0, "success": -1.0, "safety": -1.0},
    )
    intervention = load_config(
        ROOT / "configs" / "multitarget_hold2_intervention.yaml"
    )
    evaluator = ScenarioEvaluator(checkpoint, gate_config=intervention)
    action_config = evaluator.environment_config["action_space"]
    assert action_config["minimum_action_hold_steps"] == 2
    assert action_config["switch_hysteresis_steps"] == 2


def test_maritime_plots_write_png_and_vector_pdf(tmp_path: Path):
    steps = []
    for index in range(4):
        steps.append(
            {
                "time": index * 0.5,
                "ownship_position": [5.0 + index, 25.0],
                "ownship_heading": 0.0,
                "ownship_speed": 1.0,
                "target_positions": {"ts": [15.0 - index, 25.0]},
                "target_headings": {"ts": np.pi},
                "action": 7 + (index > 1),
                "q": 1.0,
                "q_hat": 0.5,
                "omega": 0.0,
                "omega_hat": 0.1,
                "m_q": 0.5,
                "m_omega": 0.2,
                "m": 0.4,
                "c": 0.3,
                "h": 0.2,
                "risk": 0.44,
                "alpha": 0.6,
                "minimum_distance": 10.0 - 2 * index,
            }
        )
    trace = {
        "method": "tmi_iqn",
        "scenario": "unit",
        "seed": 7,
        "maneuver_step": 2,
        "goal": [45.0, 25.0],
        "safety_radius": 3.0,
        "steps": steps,
        "metrics": {
            "success": 0.0,
            "collision": 0.0,
            "minimum_distance": 4.0,
            "path_length": 3.0,
            "response_time": 0.5,
        },
    }
    for produced in (
        plot_trajectory(trace, tmp_path / "trajectory"),
        plot_tmi_mechanism(trace, tmp_path / "mechanism"),
    ):
        assert produced[0].exists() and produced[0].stat().st_size > 0
        assert produced[1].exists() and produced[1].stat().st_size > 0
