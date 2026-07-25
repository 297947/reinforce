"""Configuration loading and fail-fast validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when an ACBR-SIQN configuration violates its public contract."""


PHASE1_REQUIRED_GROUPS = {
    "environment",
    "ownship",
    "target_vessels",
    "action_space",
    "observation",
    "belief",
    "prediction",
    "ship_domain",
    "short_term_risk",
    "task_network",
    "safety_iqn",
    "safety_gate",
    "colregs",
    "training",
    "evaluation",
    "logging",
    "reward",
    "safety_cost",
}


def _positive(config: dict[str, Any], key: str, group: str) -> float:
    value = config.get(key)
    if not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"{group}.{key} must be a positive number")
    return float(value)


def _two_vector(config: dict[str, Any], key: str, group: str) -> None:
    value = config.get(key)
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, (int, float)) for item in value)
    ):
        raise ConfigError(f"{group}.{key} must be a two-element numeric list")


def validate_phase1_config(config: dict[str, Any]) -> None:
    """Validate the Phase 1 environment configuration."""

    missing = sorted(PHASE1_REQUIRED_GROUPS.difference(config))
    if missing:
        raise ConfigError(f"missing required configuration groups: {missing}")
    if config.get("schema_version") != 1:
        raise ConfigError("schema_version must equal 1 for Phase 1")

    environment = config["environment"]
    _positive(environment, "integration_dt", "environment")
    _positive(environment, "integration_substeps", "environment")
    _positive(environment, "max_episode_steps", "environment")
    _positive(environment, "width", "environment")
    _positive(environment, "height", "environment")
    _two_vector(environment, "current", "environment")

    action = config["action_space"]
    expected_longitudinal = {"decelerate", "maintain", "accelerate"}
    expected_yaw = {
        "hard_port",
        "soft_port",
        "straight",
        "soft_starboard",
        "hard_starboard",
    }
    if set(action.get("longitudinal_commands", {})) != expected_longitudinal:
        raise ConfigError(
            "action_space.longitudinal_commands must define decelerate, maintain, and accelerate"
        )
    if set(action.get("yaw_rate_commands", {})) != expected_yaw:
        raise ConfigError(
            "action_space.yaw_rate_commands must define the five configured yaw commands"
        )
    if len(action["longitudinal_commands"]) * len(action["yaw_rate_commands"]) != 15:
        raise ConfigError("Phase 1 action space must contain exactly 15 actions")
    if not all(
        isinstance(value, (int, float))
        for value in (*action["longitudinal_commands"].values(), *action["yaw_rate_commands"].values())
    ):
        raise ConfigError("all action command values must be numeric")
    longitudinal = action["longitudinal_commands"]
    yaw = action["yaw_rate_commands"]
    if not (
        longitudinal["decelerate"]
        < longitudinal["maintain"]
        < longitudinal["accelerate"]
    ):
        raise ConfigError("longitudinal commands must be ordered decelerate < maintain < accelerate")
    if not (
        yaw["hard_port"]
        > yaw["soft_port"]
        > yaw["straight"]
        > yaw["soft_starboard"]
        > yaw["hard_starboard"]
    ):
        raise ConfigError("yaw commands must be ordered from hard port to hard starboard")
    _positive(action, "max_longitudinal_command_delta", "action_space")
    _positive(action, "max_yaw_rate_command_delta", "action_space")
    _positive(action, "emergency_distance", "action_space")
    if int(action.get("minimum_action_hold_steps", -1)) < 0:
        raise ConfigError("action_space.minimum_action_hold_steps must be non-negative")
    if int(action.get("switch_hysteresis_steps", 0)) < 1:
        raise ConfigError("action_space.switch_hysteresis_steps must be at least one")

    ownship = config["ownship"]
    for key in ("start", "goal"):
        _two_vector(ownship, key, "ownship")
    _positive(ownship, "max_speed", "ownship")
    _positive(ownship, "collision_radius", "ownship")

    targets = config["target_vessels"]
    _positive(targets, "max_acceleration", "target_vessels")
    _positive(targets, "max_yaw_rate", "target_vessels")
    for key in (
        "default_length",
        "default_width",
        "default_collision_radius",
        "default_max_speed",
        "history_length",
    ):
        _positive(targets, key, "target_vessels")
    drag = targets.get("default_drag_coefficient")
    if not isinstance(drag, (int, float)) or drag < 0:
        raise ConfigError("target_vessels.default_drag_coefficient must be non-negative")
    if not isinstance(targets.get("vessels"), list) or not targets["vessels"]:
        raise ConfigError("target_vessels.vessels must be a non-empty list")
    ids = [item.get("id") for item in targets["vessels"]]
    if len(ids) != len(set(ids)) or any(not item for item in ids):
        raise ConfigError("target vessel ids must be non-empty and unique")
    allowed_behaviors = {
        "CV",
        "CA_POSITIVE",
        "CA_NEGATIVE",
        "CT_LEFT",
        "CT_RIGHT",
        "COLREGS_COMPLIANT",
        "DELAYED_COMPLIANCE",
        "NON_COOPERATIVE",
        "SUDDEN_SWITCH",
        "SINGLE_MANEUVER",
        "UNSEEN_TEST_BEHAVIOR",
        "RESIDUAL_RESPONSE",
    }
    for index, vessel in enumerate(targets["vessels"]):
        _two_vector(vessel, "position", f"target_vessels.vessels[{index}]")
        if vessel.get("behavior") not in allowed_behaviors:
            raise ConfigError(
                f"target_vessels.vessels[{index}].behavior is not supported"
            )
        speed = vessel.get("speed")
        if not isinstance(speed, (int, float)) or speed < 0:
            raise ConfigError(
                f"target_vessels.vessels[{index}].speed must be non-negative"
            )

    _positive(config["observation"], "range", "observation")
    _positive(config["observation"], "max_targets", "observation")
    _positive(config["ship_domain"], "phase1_radius", "ship_domain")
    for key in ("fore", "aft", "port", "starboard"):
        _positive(config["ship_domain"], key, "ship_domain")
    _positive(
        config["short_term_risk"],
        "cpa_horizon_seconds",
        "short_term_risk",
    )
    _positive(config["short_term_risk"], "dangerous_dcpa", "short_term_risk")
    if config["task_network"].get("action_count") != 15:
        raise ConfigError("task_network.action_count must equal 15")
    for key, value in config["safety_cost"].items():
        if not isinstance(value, (int, float)) or value < 0:
            raise ConfigError(f"safety_cost.{key} must be non-negative")


def validate_phase2_config(config: dict[str, Any]) -> None:
    """Validate Phase 2 neural, replay, and CPU-training parameters."""

    validate_phase1_config(config)
    _positive(config["observation"], "max_static_obstacles", "observation")

    task = config["task_network"]
    if task.get("enabled") is not True:
        raise ConfigError("task_network.enabled must be true in Phase 2")
    _positive(task, "head_hidden_dimension", "task_network")
    encoder = task.get("shared_encoder")
    if not isinstance(encoder, dict):
        raise ConfigError("task_network.shared_encoder must be an object")
    for key in (
        "fixed_hidden_dimension",
        "target_hidden_dimension",
        "target_embedding_dimension",
        "scene_embedding_dimension",
    ):
        _positive(encoder, key, "task_network.shared_encoder")

    safety = config["safety_iqn"]
    if safety.get("enabled") is not True:
        raise ConfigError("safety_iqn.enabled must be true in Phase 2")
    for key in (
        "hidden_dimension",
        "cosine_embedding_dimension",
        "default_num_tau",
        "target_num_tau",
        "evaluation_num_tau",
        "quantile_huber_kappa",
    ):
        _positive(safety, key, "safety_iqn")
    beta = safety.get("upper_tail_beta")
    if not isinstance(beta, (int, float)) or not 0.0 <= beta < 1.0:
        raise ConfigError("safety_iqn.upper_tail_beta must lie in [0, 1)")

    training = config["training"]
    for key in (
        "batch_size",
        "replay_capacity",
        "learning_rate",
        "target_update_tau",
        "gradient_clip_norm",
        "smoke_collection_steps",
        "smoke_updates",
    ):
        _positive(training, key, "training")
    if int(training["batch_size"]) > int(training["replay_capacity"]):
        raise ConfigError("training.batch_size cannot exceed replay_capacity")
    if int(training["smoke_collection_steps"]) < int(training["batch_size"]):
        raise ConfigError("training.smoke_collection_steps must cover one batch")
    for key in ("task_gamma", "safety_gamma"):
        value = training.get(key)
        if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ConfigError(f"training.{key} must lie in [0, 1]")
    if float(training["target_update_tau"]) > 1.0:
        raise ConfigError("training.target_update_tau must not exceed one")


def validate_phase3_config(
    config: dict[str, Any],
    allow_prediction: bool = False,
    allow_safety_gate: bool = False,
    allow_action_conditioned: bool = False,
) -> None:
    """Validate Phase 3 duration-aware open-set belief parameters."""

    validate_phase2_config(config)
    belief = config["belief"]
    if belief.get("enabled") is not True:
        raise ConfigError("belief.enabled must be true in Phase 3")
    action_conditioned = belief.get("action_conditioned_transition")
    if not isinstance(action_conditioned, bool):
        raise ConfigError(
            "belief.action_conditioned_transition must be boolean"
        )
    if action_conditioned and not allow_action_conditioned:
        raise ConfigError(
            "belief.action_conditioned_transition must remain false through Phase 5"
        )
    if not allow_prediction and config["prediction"].get("enabled") is not False:
        raise ConfigError("prediction.enabled must remain false in Phase 3")
    if not allow_safety_gate and config["safety_gate"].get("enabled") is not False:
        raise ConfigError("safety_gate.enabled must remain false in Phase 3")
    expected_modes = [
        "CV",
        "CA_POSITIVE",
        "CA_NEGATIVE",
        "CT_LEFT",
        "CT_RIGHT",
        "UNKNOWN",
    ]
    if belief.get("mode_names") != expected_modes:
        raise ConfigError(
            "belief.mode_names must list the five nominal modes followed by UNKNOWN"
        )
    for key in (
        "student_t_degrees_of_freedom",
        "initial_covariance",
        "position_process_std",
        "velocity_process_std",
        "position_observation_std",
        "velocity_observation_std",
        "unknown_process_scale",
        "covariance_floor",
    ):
        _positive(belief, key, "belief")
    unknown_prior = belief.get("initial_unknown_probability")
    if not isinstance(unknown_prior, (int, float)) or not 0.0 < unknown_prior < 1.0:
        raise ConfigError("belief.initial_unknown_probability must lie in (0, 1)")

    transition = belief.get("transition")
    if not isinstance(transition, dict):
        raise ConfigError("belief.transition must be an object")
    for key in (
        "duration_time_constant",
        "unknown_entry_weight",
        "probability_floor",
    ):
        _positive(transition, key, "belief.transition")
    strength = transition.get("duration_persistence_strength")
    if not isinstance(strength, (int, float)) or strength < 0.0:
        raise ConfigError(
            "belief.transition.duration_persistence_strength must be non-negative"
        )
    maximum_stay = transition.get("maximum_stay_probability")
    if not isinstance(maximum_stay, (int, float)) or not 0.0 < maximum_stay < 1.0:
        raise ConfigError(
            "belief.transition.maximum_stay_probability must lie in (0, 1)"
        )
    for key in ("nominal_stay_probability", "unknown_stay_probability"):
        value = transition.get(key)
        if (
            not isinstance(value, (int, float))
            or not 0.0 < value <= maximum_stay
        ):
            raise ConfigError(
                f"belief.transition.{key} must lie in (0, maximum_stay_probability]"
            )
    if float(transition["probability_floor"]) >= 1.0 / len(expected_modes):
        raise ConfigError("belief.transition.probability_floor is too large")


def validate_phase4_config(
    config: dict[str, Any],
    allow_safety_gate: bool = False,
    allow_action_conditioned: bool = False,
) -> None:
    """Validate Phase 4 future prediction and candidate-risk parameters."""

    validate_phase3_config(
        config,
        allow_prediction=True,
        allow_safety_gate=allow_safety_gate,
        allow_action_conditioned=allow_action_conditioned,
    )
    prediction = config["prediction"]
    if prediction.get("enabled") is not True:
        raise ConfigError("prediction.enabled must be true in Phase 4")
    for key in (
        "horizon_steps",
        "time_step_seconds",
        "trajectory_samples",
        "position_noise_std",
        "velocity_noise_std",
        "unknown_acceleration_std",
        "unknown_yaw_rate_std",
    ):
        _positive(prediction, key, "prediction")
    if not isinstance(prediction.get("apply_command_rate_limits"), bool):
        raise ConfigError("prediction.apply_command_rate_limits must be boolean")
    decision_dt = float(config["environment"]["integration_dt"]) * int(
        config["environment"]["integration_substeps"]
    )
    if abs(float(prediction["time_step_seconds"]) - decision_dt) > 1.0e-12:
        raise ConfigError(
            "prediction.time_step_seconds must equal one environment decision interval"
        )

    domain = config["ship_domain"]
    for key in ("fore", "aft", "port", "starboard"):
        _positive(domain, key, "ship_domain")

    risk = config["short_term_risk"]
    if risk.get("enabled") is not True:
        raise ConfigError("short_term_risk.enabled must be true in Phase 4")
    for key in (
        "collision_cost",
        "domain_intrusion_cost",
        "static_obstacle_cost",
        "static_safety_distance",
        "discount_factor",
    ):
        _positive(risk, key, "short_term_risk")
    beta = risk.get("upper_tail_beta")
    if not isinstance(beta, (int, float)) or not 0.0 <= beta < 1.0:
        raise ConfigError("short_term_risk.upper_tail_beta must lie in [0, 1)")
    if float(risk["discount_factor"]) > 1.0:
        raise ConfigError("short_term_risk.discount_factor must not exceed one")
    if risk.get("multi_vessel_aggregation") not in {
        "logsumexp",
        "maximum",
        "sum",
    }:
        raise ConfigError(
            "short_term_risk.multi_vessel_aggregation must be logsumexp, "
            "maximum (ablation), or sum (ablation)"
        )
    _positive(risk, "logsumexp_eta", "short_term_risk")


def validate_phase5_config(
    config: dict[str, Any], allow_action_conditioned: bool = False
) -> None:
    """Validate Phase 5 safety-gate and COLREGs decision parameters."""

    validate_phase4_config(
        config,
        allow_safety_gate=True,
        allow_action_conditioned=allow_action_conditioned,
    )
    gate = config["safety_gate"]
    if gate.get("enabled") is not True:
        raise ConfigError("safety_gate.enabled must be true in Phase 5")
    for key in (
        "short_term_cvar_threshold",
        "collision_probability_threshold",
        "long_term_cvar_threshold",
    ):
        _positive(gate, key, "safety_gate")
    if float(gate["collision_probability_threshold"]) > 1.0:
        raise ConfigError(
            "safety_gate.collision_probability_threshold must not exceed one"
        )
    for key in ("rule_score_tolerance", "normalized_violation_tolerance"):
        value = gate.get(key)
        if not isinstance(value, (int, float)) or value < 0.0:
            raise ConfigError(f"safety_gate.{key} must be non-negative")

    colregs = config["colregs"]
    for key in (
        "head_on_bearing_tolerance_degrees",
        "head_on_heading_tolerance_degrees",
        "overtaking_heading_tolerance_degrees",
        "risk_dcpa",
        "risk_tcpa",
        "compliance_yaw_threshold",
        "candidate_compliance_speed_threshold",
        "candidate_compliance_distance_margin",
        "compliance_timeout_steps",
        "emergency_distance",
    ):
        _positive(colregs, key, "colregs")
    for key in (
        "noncompliance_probability_threshold",
        "emergency_collision_probability",
        "candidate_compliance_timely_fraction",
    ):
        value = colregs.get(key)
        if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ConfigError(f"colregs.{key} must lie in [0, 1]")
    if float(colregs["candidate_compliance_timely_fraction"]) <= 0.0:
        raise ConfigError(
            "colregs.candidate_compliance_timely_fraction must be positive"
        )
    for key in (
        "longitudinal_score_weight",
        "noncompliance_deceleration_credit",
        "give_way_starboard_scale",
        "give_way_straight_score",
        "give_way_port_scale",
    ):
        value = colregs.get(key)
        if not isinstance(value, (int, float)) or value < 0.0:
            raise ConfigError(f"colregs.{key} must be non-negative")
        if value > 1.0:
            raise ConfigError(f"colregs.{key} must not exceed one")


def validate_phase6_config(config: dict[str, Any]) -> None:
    """Validate the bounded action-conditioned transition and its ablation."""

    validate_phase5_config(config, allow_action_conditioned=True)
    belief = config["belief"]
    enabled = belief["action_conditioned_transition"]
    residual = belief.get("action_conditioned_residual")
    if not isinstance(residual, dict):
        raise ConfigError(
            "belief.action_conditioned_residual must be an object in Phase 6"
        )
    if residual.get("enabled") is not enabled:
        raise ConfigError(
            "belief.action_conditioned_residual.enabled must match "
            "belief.action_conditioned_transition"
        )
    _positive(residual, "hidden_dimension", "belief.action_conditioned_residual")
    _positive(
        residual,
        "residual_logit_bound",
        "belief.action_conditioned_residual",
    )
    _positive(residual, "feature_clip", "belief.action_conditioned_residual")
    for key in ("kl_to_base_weight", "residual_l2_weight"):
        value = residual.get(key)
        if not isinstance(value, (int, float)) or value < 0.0:
            raise ConfigError(
                f"belief.action_conditioned_residual.{key} must be non-negative"
            )
    scales = residual.get("feature_scales")
    if not isinstance(scales, dict):
        raise ConfigError(
            "belief.action_conditioned_residual.feature_scales must be an object"
        )
    for key in ("dcpa", "tcpa", "speed_command", "yaw_rate_command"):
        _positive(
            scales,
            key,
            "belief.action_conditioned_residual.feature_scales",
        )


def validate_phase7_config(config: dict[str, Any]) -> None:
    """Validate curriculum, mechanism splits, and deterministic evaluation."""

    validate_phase6_config(config)
    learned_belief = config["observation"].get("learned_belief_features")
    if not isinstance(learned_belief, dict):
        raise ConfigError(
            "observation.learned_belief_features must be an object in Phase 7"
        )
    if not isinstance(learned_belief.get("enabled"), bool):
        raise ConfigError(
            "observation.learned_belief_features.enabled must be boolean"
        )
    if learned_belief.get("schema_version") != 1:
        raise ConfigError(
            "observation.learned_belief_features.schema_version must equal 1"
        )
    for key in (
        "duration_scale",
        "position_uncertainty_scale",
        "velocity_uncertainty_scale",
    ):
        _positive(
            learned_belief,
            key,
            "observation.learned_belief_features",
        )
    allowed_behaviors = {
        "CV",
        "CA_POSITIVE",
        "CA_NEGATIVE",
        "CT_LEFT",
        "CT_RIGHT",
        "COLREGS_COMPLIANT",
        "DELAYED_COMPLIANCE",
        "NON_COOPERATIVE",
        "SUDDEN_SWITCH",
        "SINGLE_MANEUVER",
        "UNSEEN_TEST_BEHAVIOR",
        "RESIDUAL_RESPONSE",
    }
    training = config["training"]
    epsilon = training.get("exploration_epsilon")
    if not isinstance(epsilon, (int, float)) or not 0.0 <= epsilon <= 1.0:
        raise ConfigError("training.exploration_epsilon must lie in [0, 1]")
    transition_data = training.get("action_conditioned_data")
    if not isinstance(transition_data, dict):
        raise ConfigError("training.action_conditioned_data must be an object")
    if transition_data.get("dataset_version") != 3:
        raise ConfigError(
            "training.action_conditioned_data.dataset_version must equal 3"
        )
    for key in (
        "learning_rate",
        "batch_size",
        "smoke_episodes_per_scenario",
        "smoke_updates",
    ):
        _positive(
            transition_data,
            key,
            "training.action_conditioned_data",
        )
    scenarios_for_data = transition_data.get("smoke_scenarios")
    if not isinstance(scenarios_for_data, list) or not scenarios_for_data or not all(
        isinstance(item, str) and item for item in scenarios_for_data
    ):
        raise ConfigError(
            "training.action_conditioned_data.smoke_scenarios must be a "
            "non-empty string list"
        )
    seeds_for_data = transition_data.get("smoke_seeds")
    if not isinstance(seeds_for_data, list) or not seeds_for_data or not all(
        isinstance(item, int) for item in seeds_for_data
    ):
        raise ConfigError(
            "training.action_conditioned_data.smoke_seeds must be a "
            "non-empty integer list"
        )
    experiment = training.get("experiment")
    if not isinstance(experiment, dict):
        raise ConfigError("training.experiment must be an object")
    if not isinstance(experiment.get("enabled"), bool):
        raise ConfigError("training.experiment.enabled must be boolean")
    for key in (
        "total_environment_steps",
        "collection_steps_per_iteration",
        "updates_per_iteration",
        "checkpoint_interval_steps",
        "evaluation_interval_steps",
    ):
        value = experiment.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigError(
                f"training.experiment.{key} must be a positive integer"
            )
    warmup_steps = experiment.get("warmup_environment_steps")
    if (
        not isinstance(warmup_steps, int)
        or isinstance(warmup_steps, bool)
        or warmup_steps < 0
    ):
        raise ConfigError(
            "training.experiment.warmup_environment_steps must be a "
            "non-negative integer"
        )
    if warmup_steps > int(experiment["total_environment_steps"]):
        raise ConfigError(
            "training.experiment.warmup_environment_steps cannot exceed the "
            "total environment-step budget"
        )
    for key in (
        "require_residual_artifact",
        "evaluation_at_start",
        "save_at_end",
    ):
        if not isinstance(experiment.get(key), bool):
            raise ConfigError(f"training.experiment.{key} must be boolean")
    curriculum = training.get("curriculum")
    if not isinstance(curriculum, dict) or curriculum.get("enabled") is not True:
        raise ConfigError("training.curriculum must be an enabled object")
    stages = curriculum.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ConfigError("training.curriculum.stages must be a non-empty list")
    starts: list[int] = []
    names: list[str] = []
    for index, stage in enumerate(stages):
        if not isinstance(stage, dict):
            raise ConfigError(f"training.curriculum.stages[{index}] must be an object")
        name = stage.get("name")
        start = stage.get("start_step")
        if not isinstance(name, str) or not name:
            raise ConfigError(f"training.curriculum.stages[{index}].name is invalid")
        if not isinstance(start, int) or start < 0:
            raise ConfigError(f"training.curriculum.stages[{index}].start_step is invalid")
        names.append(name)
        starts.append(start)
        _positive(stage, "target_count", f"training.curriculum.stages[{index}]")
        jitter = stage.get("spawn_jitter")
        if not isinstance(jitter, (int, float)) or jitter < 0.0:
            raise ConfigError(
                f"training.curriculum.stages[{index}].spawn_jitter must be non-negative"
            )
        families = stage.get("behavior_families")
        if not isinstance(families, list) or not families:
            raise ConfigError(
                f"training.curriculum.stages[{index}].behavior_families is invalid"
            )
        if not set(families).issubset(allowed_behaviors):
            raise ConfigError(
                f"training.curriculum.stages[{index}] contains an unsupported behavior"
            )
    if starts[0] != 0 or starts != sorted(starts) or len(starts) != len(set(starts)):
        raise ConfigError("curriculum start steps must begin at zero and be unique/ordered")
    if len(names) != len(set(names)):
        raise ConfigError("curriculum stage names must be unique")

    evaluation = config["evaluation"]
    if not isinstance(evaluation.get("oracle"), bool):
        raise ConfigError("evaluation.oracle must be boolean")
    if "scenario_episode_steps_override" in evaluation:
        _positive(
            evaluation,
            "scenario_episode_steps_override",
            "evaluation",
        )
    seeds = evaluation.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(
        isinstance(seed, int) for seed in seeds
    ):
        raise ConfigError("evaluation.seeds must be a non-empty integer list")
    periodic_seeds = evaluation.get("periodic_seeds")
    if (
        not isinstance(periodic_seeds, list)
        or not periodic_seeds
        or not all(
            isinstance(seed, int) and not isinstance(seed, bool)
            for seed in periodic_seeds
        )
    ):
        raise ConfigError(
            "evaluation.periodic_seeds must be a non-empty integer list"
        )
    periodic_ids = evaluation.get("periodic_scenario_ids")
    if (
        not isinstance(periodic_ids, list)
        or not periodic_ids
        or not all(isinstance(item, str) and item for item in periodic_ids)
    ):
        raise ConfigError(
            "evaluation.periodic_scenario_ids must be a non-empty string list"
        )
    if len(periodic_ids) != len(set(periodic_ids)):
        raise ConfigError("evaluation.periodic_scenario_ids must be unique")
    _positive(evaluation, "calibration_bins", "evaluation")
    threshold = evaluation.get("switch_probability_threshold")
    if not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
        raise ConfigError(
            "evaluation.switch_probability_threshold must lie in [0, 1]"
        )
    window = evaluation.get("switch_detection_window")
    if not isinstance(window, int) or window < 0:
        raise ConfigError("evaluation.switch_detection_window must be non-negative")
    family_split = evaluation.get("behavior_family_split")
    if not isinstance(family_split, dict):
        raise ConfigError("evaluation.behavior_family_split must be an object")
    partitions: list[set[str]] = []
    for name in ("train", "validation", "test_unseen"):
        families = family_split.get(name)
        if not isinstance(families, list) or not families:
            raise ConfigError(
                f"evaluation.behavior_family_split.{name} must be non-empty"
            )
        partitions.append(set(str(item) for item in families))
    if (
        partitions[0] & partitions[1]
        or partitions[0] & partitions[2]
        or partitions[1] & partitions[2]
    ):
        raise ConfigError("behavior-family partitions must be disjoint")
    if "UNSEEN_TEST_BEHAVIOR" not in partitions[2]:
        raise ConfigError(
            "evaluation.behavior_family_split.test_unseen must contain UNSEEN_TEST_BEHAVIOR"
        )
    if not set().union(*partitions).issubset(allowed_behaviors):
        raise ConfigError("evaluation behavior-family split contains an unsupported family")
    scenarios = evaluation.get("canonical_scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ConfigError("evaluation.canonical_scenarios must be a non-empty list")
    required_ids = {
        "head_on",
        "starboard_crossing",
        "port_crossing",
        "overtaking",
        "delayed_maneuver",
        "non_compliance",
    }
    scenario_ids = {str(item.get("id")) for item in scenarios if isinstance(item, dict)}
    if not required_ids.issubset(scenario_ids):
        raise ConfigError(
            f"evaluation.canonical_scenarios is missing {sorted(required_ids - scenario_ids)}"
        )
    if len(scenario_ids) != len(scenarios):
        raise ConfigError("canonical scenario ids must be unique and non-empty")
    unknown_periodic_ids = set(periodic_ids).difference(scenario_ids)
    if unknown_periodic_ids:
        raise ConfigError(
            "evaluation.periodic_scenario_ids contains unknown scenarios: "
            f"{sorted(unknown_periodic_ids)}"
        )
    partitioned_families = set().union(*partitions)
    for index, scenario in enumerate(scenarios):
        if not isinstance(scenario.get("encounter"), str) or not scenario["encounter"]:
            raise ConfigError(
                f"evaluation.canonical_scenarios[{index}].encounter is invalid"
            )
        if not isinstance(scenario.get("ownship"), dict):
            raise ConfigError(
                f"evaluation.canonical_scenarios[{index}].ownship must be an object"
            )
        if not isinstance(scenario.get("seed_offset"), int):
            raise ConfigError(
                f"evaluation.canonical_scenarios[{index}].seed_offset must be an integer"
            )
        targets = scenario.get("targets")
        if not isinstance(targets, list) or not targets:
            raise ConfigError(
                f"evaluation.canonical_scenarios[{index}].targets must be non-empty"
            )
        if any(target.get("behavior") not in partitioned_families for target in targets):
            raise ConfigError(
                f"evaluation.canonical_scenarios[{index}] uses an unpartitioned behavior"
            )
        _two_vector(scenario, "current", f"evaluation.canonical_scenarios[{index}]")
        _positive(
            scenario,
            "max_episode_steps",
            f"evaluation.canonical_scenarios[{index}]",
        )

    logging = config["logging"]
    for key in ("directory", "level", "run_name", "event_log"):
        if not isinstance(logging.get(key), str) or not logging[key].strip():
            raise ConfigError(f"logging.{key} must be a non-empty string")
    if Path(logging["event_log"]).name != logging["event_log"]:
        raise ConfigError("logging.event_log must be a file name, not a path")


def validate_config(config: dict[str, Any]) -> None:
    """Validate a legacy-wrapper or implemented ACBR phase configuration."""

    mode = config.get("mode")
    if mode == "legacy":
        for key in ("training_config", "dqn_checkpoint", "iqn_checkpoint", "seed", "smoke_steps"):
            if key not in config:
                raise ConfigError(f"legacy configuration is missing {key}")
        return
    if mode == "acbr_phase1":
        validate_phase1_config(config)
        return
    if mode == "acbr_phase2":
        validate_phase2_config(config)
        return
    if mode == "acbr_phase3":
        validate_phase3_config(config)
        return
    if mode == "acbr_phase4":
        validate_phase4_config(config)
        return
    if mode == "acbr_phase5":
        validate_phase5_config(config)
        return
    if mode == "acbr_phase6":
        validate_phase6_config(config)
        return
    if mode == "acbr_phase7":
        validate_phase7_config(config)
        return
    raise ConfigError(f"unsupported configuration mode: {mode!r}")


def _deep_merge_config(
    parent: dict[str, Any], child: dict[str, Any]
) -> dict[str, Any]:
    """Recursively merge objects while replacing scalar and list values."""

    merged = copy.deepcopy(parent)
    for key, value in child.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge_config(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_config_tree(
    config_path: Path, loading: tuple[Path, ...]
) -> dict[str, Any]:
    """Load one JSON object and resolve an optional relative parent."""

    config_path = config_path.resolve()
    if not config_path.is_file():
        raise ConfigError(f"configuration file does not exist: {config_path}")
    if config_path in loading:
        cycle = " -> ".join(str(item) for item in (*loading, config_path))
        raise ConfigError(f"configuration inheritance cycle detected: {cycle}")
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConfigError("top-level configuration must be an object")
    parent_reference = config.pop("extends", None)
    if parent_reference is None:
        return config
    if not isinstance(parent_reference, str) or not parent_reference.strip():
        raise ConfigError("configuration extends must be a non-empty relative path")
    parent_path = Path(parent_reference)
    if parent_path.is_absolute():
        raise ConfigError("configuration extends must use a relative path")
    parent = _load_config_tree(
        config_path.parent / parent_path,
        (*loading, config_path),
    )
    return _deep_merge_config(parent, config)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load, recursively inherit, and validate one resolved JSON config."""

    config = _load_config_tree(Path(path), ())
    validate_config(config)
    return config
