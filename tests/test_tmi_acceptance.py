from __future__ import annotations

from pathlib import Path

import pytest

from acbr_siqn.environment.contracts import SceneObservation, TargetObservation
from tmi_iqn.config import load_config, make_environment_config, validate_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.experiment import TMIExperiment
from tmi_iqn.risk import TMIRiskTracker


ROOT = Path(__file__).resolve().parents[1]


def _observation(velocity: tuple[float, float]) -> SceneObservation:
    target = TargetObservation(
        "target", (10.0, 0.0), velocity, 10.0, 0.0, 0.0, 1.0
    )
    return SceneObservation(
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (20.0, 0.0, 20.0, 0.0),
        (0.0, 0.0), (), (target,), (), (), (),
    )


def test_closing_speed_and_los_rate_sign_conventions():
    config = load_config(ROOT / "configs" / "smoke_test.yaml")
    approaching = TMIRiskTracker(config).evaluate(_observation((-1.0, 0.0)))
    departing = TMIRiskTracker(config).evaluate(_observation((1.0, 0.0)))
    positive_los = TMIRiskTracker(config).evaluate(_observation((0.0, 1.0)))
    negative_los = TMIRiskTracker(config).evaluate(_observation((0.0, -1.0)))
    assert approaching.targets[0].q > 0.0
    assert departing.targets[0].q < 0.0
    assert positive_los.targets[0].omega > 0.0
    assert negative_los.targets[0].omega < 0.0


def test_tmi_environment_has_no_cpa_safety_cost():
    config = load_config(ROOT / "configs" / "smoke_test.yaml")
    environment = TMIEnv(make_environment_config(config), seed=3)
    environment.reset(seed=3)
    result = environment.step(environment.action_space.neutral_index)
    assert result.info.safety.dangerous_cpa == 0.0


def test_invalid_risk_constraints_fail_fast():
    config = load_config(ROOT / "configs" / "smoke_test.yaml")
    config["d_activate"] = config["d_safe"]
    with pytest.raises(ValueError, match="d_activate"):
        validate_config(config)


def test_optional_cpa_baseline_cannot_enter_tmi_training(tmp_path: Path):
    config = load_config(ROOT / "configs" / "cpa_iqn.yaml")
    with pytest.raises(NotImplementedError, match="optional disabled baseline"):
        TMIExperiment(config, run_directory=tmp_path / "cpa")
