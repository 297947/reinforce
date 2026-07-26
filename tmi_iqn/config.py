"""YAML configuration loading, inheritance, validation, and environment adaptation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import yaml


SUPPORTED_METHODS = {
    "dqn",
    "iqn_rn",
    "iqn_fixed",
    "distance_iqn",
    "los_iqn",
    "tmi_iqn",
    "cpa_iqn",
}
SUPPORTED_VARIANTS = {
    "tmi",
    "risk_neutral",
    "fixed",
    "distance",
    "los",
    "no_innovation",
    "speed_magnitude",
    "adjacent_difference",
    "closing_only",
    "los_only",
    "cpa",
}
SUPPORTED_SCENE_ENCODERS = {"flat", "target_deep_sets"}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    if bool(override.get("_replace", False)):
        return {
            key: copy.deepcopy(value)
            for key, value in override.items()
            if key != "_replace"
        }
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path, _stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML file with relative ``_base`` inheritance and strict validation."""

    source = Path(path).expanduser().resolve()
    if source in _stack:
        chain = " -> ".join(str(item) for item in (*_stack, source))
        raise ValueError(f"cyclic configuration inheritance: {chain}")
    if not source.is_file():
        raise FileNotFoundError(f"configuration does not exist: {source}")
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("configuration root must be a mapping")
    base_name = loaded.pop("_base", None)
    if base_name is not None:
        if not isinstance(base_name, str):
            raise ValueError("_base must be a relative YAML path")
        base = load_config(source.parent / base_name, (*_stack, source))
        loaded = _deep_merge(base, loaded)
    include_names = loaded.pop("_includes", ())
    if isinstance(include_names, str):
        include_names = (include_names,)
    if not isinstance(include_names, (list, tuple)):
        raise ValueError("_includes must be a path or list of relative YAML paths")
    for include_name in include_names:
        include_path = (source.parent / str(include_name)).resolve()
        included = yaml.safe_load(include_path.read_text(encoding="utf-8"))
        if not isinstance(included, dict):
            raise ValueError(f"included configuration must be a mapping: {include_path}")
        loaded = _deep_merge(loaded, included)
    validate_config(loaded)
    loaded["_config_path"] = str(source)
    return loaded


def validate_config(config: dict[str, Any]) -> None:
    """Fail fast when a TMI experiment violates mathematical constraints."""

    required = (
        "method",
        "seed",
        "device",
        "cpu_threads",
        "max_environment_steps",
        "max_episodes",
        "max_steps_per_episode",
        "batch_size",
        "replay_capacity",
        "learning_rate",
        "gamma",
        "target_update_interval",
        "train_frequency",
        "gradient_steps",
        "warmup_steps",
        "num_quantiles_train",
        "num_quantiles_action",
        "rho",
        "q0",
        "omega0",
        "lambda_omega",
        "lambda_m",
        "d_safe",
        "d_activate",
        "q_activate",
        "omega_activate",
        "alpha_min",
        "eta",
        "risk_variant",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"missing required configuration keys: {missing}")
    if config["method"] not in SUPPORTED_METHODS:
        raise ValueError(f"unsupported method {config['method']!r}")
    if config["risk_variant"] not in SUPPORTED_VARIANTS:
        raise ValueError(f"unsupported risk_variant {config['risk_variant']!r}")
    scene_encoder = str(config.get("scene_encoder", "flat"))
    if scene_encoder not in SUPPORTED_SCENE_ENCODERS:
        raise ValueError(f"unsupported scene_encoder {scene_encoder!r}")
    if scene_encoder == "target_deep_sets":
        if int(config.get("target_set_hidden_dimension", 0)) <= 0:
            raise ValueError(
                "target_set_hidden_dimension must be positive for target_deep_sets"
            )
    if str(config["device"]).lower() != "cpu":
        raise ValueError("the paper configuration defaults to and currently supports CPU")
    positive = (
        "cpu_threads",
        "max_environment_steps",
        "max_episodes",
        "max_steps_per_episode",
        "batch_size",
        "replay_capacity",
        "learning_rate",
        "gamma",
        "target_update_interval",
        "train_frequency",
        "gradient_steps",
        "num_quantiles_train",
        "num_quantiles_action",
        "q0",
        "omega0",
        "d_safe",
        "d_activate",
        "q_activate",
        "omega_activate",
        "eta",
    )
    for key in positive:
        if float(config[key]) <= 0.0:
            raise ValueError(f"{key} must be positive")
    if int(config["replay_capacity"]) < int(config["batch_size"]):
        raise ValueError("replay_capacity must be at least batch_size")
    if int(config["max_episodes"]) <= 0 or int(config["max_environment_steps"]) <= 0:
        raise ValueError("max_episodes and max_environment_steps must be positive")
    families = config.get("scenario_distribution", {}).get("families", {})
    if not families or any(float(value) <= 0.0 for value in families.values()):
        raise ValueError("scenario family weights must all be positive")
    if not np.isclose(sum(float(value) for value in families.values()), 1.0):
        raise ValueError("scenario family weights must sum to one")
    if not 0.0 < float(config["rho"]) < 1.0:
        raise ValueError("rho must lie strictly in (0, 1)")
    if float(config["lambda_omega"]) < 0.0:
        raise ValueError("lambda_omega must be non-negative")
    if not 0.0 <= float(config["lambda_m"]) <= 1.0:
        raise ValueError("lambda_m must lie in [0, 1]")
    if not float(config["d_activate"]) > float(config["d_safe"]) > 0.0:
        raise ValueError("d_activate must be greater than d_safe > 0")
    if not 0.0 < float(config["alpha_min"]) <= 1.0:
        raise ValueError("alpha_min must lie in (0, 1]")
    if "fixed_alpha" in config and not 0.0 < float(config["fixed_alpha"]) <= 1.0:
        raise ValueError("fixed_alpha must lie in (0, 1]")
    multitarget = config.get("multitarget_scenarios")
    if multitarget is not None:
        required_families = {"common", "secondary_after_primary", "frequent_risk_ranking"}
        missing_families = required_families.difference(multitarget)
        if missing_families:
            raise ValueError(
                "multitarget_scenarios misses configured groups: "
                f"{sorted(missing_families)}"
            )
        patterns = multitarget["frequent_risk_ranking"].get("patterns", ())
        required_patterns = {
            "dominant",
            "close_same_action",
            "close_switch",
            "one_switch",
            "multi_switch",
            "ranking_no_action",
            "ranking_replan",
        }
        if not required_patterns.issubset(patterns):
            raise ValueError("frequent_risk_ranking patterns do not cover the gate cases")
    gate = config.get("multitarget_gate")
    if gate is not None:
        for key in (
            "danger_valid_rate",
            "solvable_rate",
            "maximum_unsolvable_rate",
            "maximum_invalid_geometry_rate",
        ):
            if not 0.0 <= float(gate[key]) <= 1.0:
                raise ValueError(f"multitarget_gate.{key} must lie in [0,1]")


def make_environment_config(config: dict[str, Any]) -> dict[str, Any]:
    """Adapt TMI YAML to the preserved single-ownship environment contract."""

    environment = copy.deepcopy(config["environment"])
    environment["max_episode_steps"] = int(config["max_steps_per_episode"])
    observation = {
        "range": float(config["observation_range"]),
        "max_targets": int(config["max_targets"]),
        "include_true_behavior": False,
    }
    domain = copy.deepcopy(config["ship_domain"])
    domain["phase1_radius"] = max(float(value) for value in domain.values())
    safety_cost = copy.deepcopy(config["safety_cost"])
    # CPA is explicitly absent from the TMI learning signal.
    safety_cost["dangerous_cpa"] = 0.0
    return {
        "schema_version": 1,
        "mode": "acbr_phase1",
        "environment": environment,
        "ownship": copy.deepcopy(config["ownship"]),
        "target_vessels": copy.deepcopy(config["target_vessels"]),
        "action_space": copy.deepcopy(config["action_space"]),
        "observation": observation,
        "belief": {"enabled": False, "action_conditioned_transition": False},
        "prediction": {"enabled": False},
        "ship_domain": domain,
        "short_term_risk": {
            "enabled": False,
            "cpa_horizon_seconds": 20.0,
            "dangerous_dcpa": 3.0,
        },
        "task_network": {"enabled": False, "action_count": 15},
        "safety_iqn": {"enabled": False},
        "safety_gate": {"enabled": False},
        "colregs": {"phase1_diagnostic_range": 15.0, "score_tolerance": 0.05},
        "reward": copy.deepcopy(config["reward"]),
        "safety_cost": safety_cost,
        "training": {"device": "cpu", "seed": int(config["seed"])},
        "evaluation": {"oracle": False},
        "logging": {"directory": "runs", "level": "INFO"},
    }
