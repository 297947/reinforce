"""Phase 7 curriculum ordering and deterministic stage resolution."""

from __future__ import annotations

from acbr_siqn.training.curriculum import CurriculumSchedule
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE7_CONFIG


def test_curriculum_stages_follow_configured_environment_steps() -> None:
    config = load_config(PHASE7_CONFIG)
    schedule = CurriculumSchedule(config["training"]["curriculum"])
    assert schedule.stage_for_step(0).name == "single_nominal"
    assert schedule.stage_for_step(4).name == "mode_switch"
    assert schedule.stage_for_step(8).name == "mixed_traffic"


def test_curriculum_resolution_is_deterministic_and_does_not_mutate_source() -> None:
    config = load_config(PHASE7_CONFIG)
    schedule = CurriculumSchedule(config["training"]["curriculum"])
    original_count = len(config["target_vessels"]["vessels"])
    first = schedule.apply(config, environment_step=4, seed=71)
    second = schedule.apply(config, environment_step=4, seed=71)
    assert first["target_vessels"]["vessels"] == second["target_vessels"]["vessels"]
    assert len(first["target_vessels"]["vessels"]) == 2
    assert {item["behavior"] for item in first["target_vessels"]["vessels"]}.issubset(
        {"CV", "SUDDEN_SWITCH"}
    )
    assert len(config["target_vessels"]["vessels"]) == original_count
