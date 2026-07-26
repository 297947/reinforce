"""Pre-registered multi-target action-stability diagnostic tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tmi_iqn.action_stability import (
    StabilitySource,
    _auc,
    analyze_stability_gate,
)
from tmi_iqn.config import load_config


def _row(seed: int, step: int, action: int, target: str, risk: float) -> dict:
    heading = (-1.0, 0.0, 1.0)[action % 3]
    return {
        "scenario_seed": seed,
        "step": step,
        "selected_action": action,
        "applied_heading_command": heading,
        "applied_speed_command": 0.2,
        "max_risk_target_id": target,
        "risk_margin_top1_top2": 0.01,
        "full_distribution_mean_q": [0.0, 1.0, 0.5],
        "lower_tail_q": [0.0, 0.5, 1.0],
        "risk": risk,
        "alpha": 1.0 - risk,
        "collision": False,
    }


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    directory = tmp_path / "diagnostic"
    (directory / "reports").mkdir(parents=True)
    (directory / "steps").mkdir()
    per_episode = []
    rows = []
    for seed, collision in ((10, False), (11, True)):
        per_episode.append(
            {
                "family": "frequent_risk_ranking",
                "scenario_seed": seed,
                "validation": {
                    "potential_conflict": True,
                    "solvable": True,
                    "invalid_geometry": False,
                },
            }
        )
        episode = [
            _row(seed, 0, 0, "a", 0.1),
            _row(seed, 1, 2, "b", 0.2 if not collision else 0.8),
            _row(seed, 2, 0, "b", 0.2 if not collision else 0.9),
        ]
        episode[-1]["collision"] = collision
        rows.extend(episode)
    (directory / "reports" / "frozen_multitarget_diagnostics.json").write_text(
        json.dumps({"per_episode": per_episode}), encoding="utf-8"
    )
    with (directory / "steps" / "frequent_risk_ranking_steps.jsonl").open(
        "w", encoding="utf-8"
    ) as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    config = {
        "schema_version": 1,
        "analysis": {
            "collision_horizon_steps": 2,
            "risk_action_coupling_window_steps": 1,
            "risk_near_tie_absolute_margin": 0.02,
            "q_near_tie_relative_margin": 0.6,
            "command_zero_tolerance": 1.0e-9,
            "reliability_bins": 5,
        },
        "integrity_gate": {
            "minimum_valid_and_solvable_episodes_per_family": 2,
            "minimum_logged_steps_per_family": 6,
            "require_finite_metrics": True,
            "require_both_collision_labels": True,
        },
        "performance_gate": {
            "training_seeds": [10],
            "methods": ["tmi_iqn", "los_iqn", "speed_magnitude"],
            "maximum_tmi_minus_los_collision_rate": 0.0,
            "maximum_tmi_minus_los_reverse_switch_rate": 0.02,
            "minimum_future_collision_risk_auc": 0.55,
            "minimum_speed_magnitude_collision_effect": 0.05,
        },
    }
    config_path = tmp_path / "gate.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return directory, config_path


def test_auc_handles_ties_and_direction() -> None:
    assert _auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert _auc([0.8, 0.9, 0.1, 0.2], [0, 0, 1, 1]) == pytest.approx(0.0)
    assert _auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)


def test_stability_gate_detects_oscillation_coupling_and_auc(tmp_path: Path) -> None:
    directory, config = _fixture(tmp_path)
    result = analyze_stability_gate(
        [StabilitySource("tmi_iqn", 10, directory)], config
    )
    metrics = result["sources"][0]["families"]["frequent_risk_ranking"]
    assert metrics["episodes"] == 2
    assert metrics["aba_oscillation_rate"] == pytest.approx(1.0)
    assert metrics["risk_switch_action_coupling_rate"] == pytest.approx(1.0)
    assert metrics["future_collision_positive_steps"] == 2
    assert metrics["risk_future_collision_auc"] > 0.9
    assert metrics["future_minus_nonfuture_reverse_switch_rate"] > 0.0
    assert result["additional_seed_training_authorized"]
    assert not result["performance_gate_passed"]


def test_performance_gate_requires_non_equivalent_speed_effect(tmp_path: Path) -> None:
    directory, config = _fixture(tmp_path)
    result = analyze_stability_gate(
        [
            StabilitySource(method, 10, directory)
            for method in ("tmi_iqn", "los_iqn", "speed_magnitude")
        ],
        config,
    )
    assert result["performance_checks"]["tmi_iqn.complete_training_seeds"]
    assert result["performance_checks"]["los_iqn.complete_training_seeds"]
    assert not result["performance_checks"][
        "speed_magnitude_non_equivalent_collision_effect"
    ]
    aggregate = result["aggregate_by_method"]["tmi_iqn"]["families"]
    assert aggregate["frequent_risk_ranking"]["collision_rate"]["count"] == 1


@pytest.mark.parametrize("seed", [2027, 2028])
def test_multiseed_method_configs_differ_only_by_method_and_risk(seed: int) -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    paths = (
        root / f"multitarget_gate_100k_seed{seed}.yaml",
        root / f"gate_100k_los_seed{seed}.yaml",
        root / f"gate_100k_speed_magnitude_seed{seed}.yaml",
    )
    configs = [load_config(path) for path in paths]
    assert {int(config["seed"]) for config in configs} == {seed}
    assert {int(config["max_environment_steps"]) for config in configs} == {100000}
    normalized = []
    for config in configs:
        normalized.append(
            {
                key: value
                for key, value in config.items()
                if key not in {"method", "risk_variant", "_config_path"}
            }
        )
    assert normalized[0] == normalized[1] == normalized[2]
