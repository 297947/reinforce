from __future__ import annotations

import copy
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from acbr_siqn.environment.contracts import SceneObservation, TargetObservation
from tmi_iqn.config import load_config, make_environment_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.experiment import TMIExperiment, _diagnostic_target_rows
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.response_time import compute_response_time
from tmi_iqn.risk import TMIRiskTracker
from tmi_iqn.scenarios import apply_scenario, randomize_multitarget_scenario
from tmi_iqn.training_scenarios import (
    TrainingScenarioGenerator,
    apply_training_scenario,
    validate_training_scenario,
)


ROOT = Path(__file__).resolve().parents[1]


def gate_config() -> dict:
    return load_config(ROOT / "configs" / "multitarget_smoke_20k.yaml")


def signature(scenario) -> tuple:
    return (
        tuple(scenario.ownship["start"]),
        tuple(scenario.ownship["goal"]),
        tuple(
            (
                item["id"],
                tuple(item["position"]),
                item["heading"],
                item["speed"],
                item["behavior"],
                tuple(sorted(item["behavior_parameters"].items())),
            )
            for item in scenario.targets
        ),
        scenario.maneuver_steps,
        scenario.mirror,
        scenario.pattern,
    )


def observation(
    targets: list[tuple[str, tuple[float, float], tuple[float, float]]]
) -> SceneObservation:
    return SceneObservation(
        ownship=(0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
        goal_relative=(20.0, 0.0, 20.0, 0.0),
        current_disturbance=(0.0, 0.0),
        static_obstacles=(),
        targets=tuple(
            TargetObservation(
                target_id=target_id,
                relative_position=position,
                relative_velocity=velocity,
                distance=float(np.linalg.norm(position)),
                bearing=float(np.arctan2(position[1], position[0])),
                heading_difference=0.0,
                speed=float(np.linalg.norm(np.asarray(velocity) + np.array([1.0, 0.0]))),
            )
            for target_id, position, velocity in targets
        ),
        target_history=(),
        encounters=(),
        belief_summaries=(),
    )


def test_randomized_multitarget_scenarios_are_seeded_unique_and_mirrored():
    settings = gate_config()["multitarget_scenarios"]
    for family in ("secondary_after_primary", "frequent_risk_ranking"):
        first = randomize_multitarget_scenario(family, 300123, settings)
        repeated = randomize_multitarget_scenario(family, 300123, settings)
        assert signature(first) == signature(repeated)
        signatures = {
            signature(randomize_multitarget_scenario(family, 300000 + seed, settings))
            for seed in range(300)
        }
        assert len(signatures) == 300
        mirrors = {
            randomize_multitarget_scenario(family, 300000 + seed, settings).mirror
            for seed in range(100)
        }
        assert mirrors == {"port_starboard", "starboard_port"}

    scenario = randomize_multitarget_scenario(
        "secondary_after_primary", 300123, settings
    )
    center = settings["common"]["center_y"]
    primary_side = np.sign(scenario.targets[0]["position"][1] - center)
    secondary_side = np.sign(scenario.targets[1]["position"][1] - center)
    assert primary_side == -secondary_side
    assert all(1 <= step < scenario.max_steps for step in scenario.maneuver_steps)


def test_target_maneuver_occurs_and_both_targets_remain_observable():
    config = gate_config()
    realized = randomize_multitarget_scenario(
        "secondary_after_primary", 300001, config["multitarget_scenarios"]
    )
    base = make_environment_config(config)
    env_config = apply_scenario(base, realized)
    env = TMIEnv(env_config, seed=31)
    vectorizer = SceneVectorizer(config)
    tracker = TMIRiskTracker(config)
    current, _ = env.reset(seed=31)
    seen = {item.target_id for item in current.targets}
    tracker.evaluate(current)
    before = {
        target.target_id: (target.heading, target.speed) for target in env.targets
    }
    changed = False
    for _ in range(max(realized.maneuver_steps) + 3):
        result = env.step(env.action_space.neutral_index)
        current = result.observation
        vector = vectorizer.encode(current)
        target_matrix = vector[
            vectorizer.FIXED_FEATURES
            + vectorizer.max_static * vectorizer.STATIC_FEATURES :
        ].reshape(vectorizer.max_targets, vectorizer.TARGET_FEATURES)
        assert int(np.count_nonzero(target_matrix[:, -1])) == len(current.targets)
        seen.update(item.target_id for item in current.targets)
        tracker.evaluate(current)
        changed = changed or any(
            not np.allclose(before[target.target_id], (target.heading, target.speed))
            for target in env.targets
        )
        if result.terminated or result.truncated:
            break
    assert {"primary", "secondary"} <= seen
    assert changed
    assert set(tracker.state_dict()["ema"]) == {"primary", "secondary"}


def test_risk_primary_switches_by_target_id_and_ema_survives_slot_reordering():
    tracker = TMIRiskTracker(gate_config())
    first = tracker.evaluate(
        observation(
            [
                ("a", (8.0, 0.0), (-2.0, 0.0)),
                ("b", (11.0, 1.0), (-0.4, 0.0)),
            ]
        )
    )
    second = tracker.evaluate(
        observation(
            [
                ("b", (7.0, 0.0), (-2.5, 0.0)),
                ("a", (10.0, 1.0), (0.5, 0.0)),
            ]
        )
    )
    assert max(first.targets, key=lambda item: item.risk).target_id == "a"
    assert max(second.targets, key=lambda item: item.risk).target_id == "b"
    assert set(tracker.state_dict()["ema"]) == {"a", "b"}


def test_diagnostic_rows_preserve_observed_target_when_risk_is_missing():
    complete = observation(
        [
            ("primary", (8.0, 0.0), (-2.0, 0.0)),
            ("secondary", (11.0, 1.0), (-0.4, 0.0)),
        ]
    )
    partial_risk = TMIRiskTracker(gate_config()).evaluate(
        observation([("secondary", (11.0, 1.0), (-0.4, 0.0))])
    )
    rows = _diagnostic_target_rows(complete, partial_risk, {}, max_targets=3)
    assert rows[0]["target_id"] == "primary"
    assert rows[0]["target_mask"]
    assert not rows[0]["risk_available"]
    assert rows[0]["R_i"] is None
    assert rows[1]["target_id"] == "secondary"
    assert rows[1]["risk_available"]
    assert not rows[2]["target_mask"]


def test_scenario_validation_finds_pressure_solution_and_response_window():
    config = gate_config()
    generator = TrainingScenarioGenerator(config, 123)
    generator.manifest_by_stage.clear()
    scenario = generator.sample_family("secondary_after_primary", 0)
    validated, evidence = validate_training_scenario(
        make_environment_config(config), scenario, config, seed=700
    )
    assert evidence.potential_conflict
    assert evidence.solvable
    assert evidence.neutral.collision or evidence.neutral.safety_domain_intrusion
    assert not evidence.best_avoidance.collision
    assert evidence.available_response_steps >= config["scenario_validation"][
        "minimum_response_steps"
    ]
    assert validated.metadata.available_response_time > 0.0

    invalid = replace(
        scenario,
        targets=(
            {
                **scenario.targets[0],
                "position": list(scenario.ownship["start"]),
            },
            *scenario.targets[1:],
        ),
    )
    _, invalid_evidence = validate_training_scenario(
        make_environment_config(config), invalid, config, seed=701
    )
    assert invalid_evidence.invalid_geometry


def test_response_time_requires_persistence_and_reports_missing_values():
    config = gate_config()["multitarget_gate"]

    def step(action: int, distance: float, prediction: float) -> dict:
        return {
            "action": action,
            "maximum_closing_rate": 1.0,
            "minimum_abs_los_rate": 0.01,
            "predicted_minimum_distance": prediction,
            "minimum_distance": distance,
        }

    steps = [
        step(7, 8.0, 2.0),
        step(7, 7.5, 2.0),
        step(7, 7.0, 2.0),
        step(8, 6.5, 2.0),  # one-step jitter: ignored
        step(7, 6.0, 2.0),
        step(9, 5.8, 2.2),
        step(9, 6.0, 2.5),
        step(9, 6.4, 2.8),
    ]
    response = compute_response_time(steps, event=2, decision_dt=0.5, config=config)
    assert response.pre_maneuver_reference_action == 7
    assert response.first_action_change_step == 5
    assert response.first_action_response_time == 1.5
    assert response.effective_response_step == 5
    assert response.response_success

    no_response = compute_response_time(steps[:5], 2, 0.5, config)
    assert no_response.first_action_change_step is None
    assert no_response.first_action_response_time is None
    assert not no_response.response_success

    no_event = compute_response_time(steps, None, 0.5, config)
    assert no_event.maneuver_trigger_step is None
    assert no_event.response_success is None


def _assert_nested_equal(left, right) -> None:
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_nested_equal(first, second)
    else:
        assert left == right


def test_evaluation_isolates_rng_replay_optimizer_and_global_step(tmp_path: Path):
    config = load_config(ROOT / "configs" / "smoke_test.yaml")
    config.update(
        {
            "max_steps_per_episode": 3,
            "eval_episodes": 1,
            "tensorboard": False,
            "generate_plots": False,
        }
    )
    experiment = TMIExperiment(config, run_directory=tmp_path / "isolation")
    experiment.fixed_evaluation_scenarios = ()
    before = {
        "agent": copy.deepcopy(experiment.agent.state_dict()),
        "replay": copy.deepcopy(experiment.replay.state_dict()),
        "scenario": copy.deepcopy(experiment.scenario_generator.state_dict()),
        "global_step": experiment.global_step,
        "episode": experiment.episode,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
    }
    experiment._evaluate(1)
    after = {
        "agent": experiment.agent.state_dict(),
        "replay": experiment.replay.state_dict(),
        "scenario": experiment.scenario_generator.state_dict(),
        "global_step": experiment.global_step,
        "episode": experiment.episode,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    experiment.logger.close()
    _assert_nested_equal(before, after)


def test_paired_methods_consume_identical_scenario_seed_streams():
    paths = (
        ROOT / "configs" / "multitarget_gate_100k.yaml",
        ROOT / "configs" / "gate_100k_los.yaml",
        ROOT / "configs" / "gate_100k_speed_magnitude.yaml",
    )
    streams = []
    distributions = []
    shared_configs = []
    for path in paths:
        config = load_config(path)
        generator = TrainingScenarioGenerator(config, int(config["seed"]) + 101)
        generator.manifest_by_stage.clear()
        streams.append(
            [
                (
                    generator.sample(step).metadata.scenario_family,
                    generator.sample_index,
                )
                for step in range(20)
            ]
        )
        distributions.append(config["scenario_distribution"])
        shared_configs.append(
            {
                key: value
                for key, value in config.items()
                if key not in {"method", "risk_variant", "_config_path"}
            }
        )
    assert streams[0] == streams[1] == streams[2]
    assert distributions[0] == distributions[1] == distributions[2]
    assert shared_configs[0] == shared_configs[1] == shared_configs[2]
