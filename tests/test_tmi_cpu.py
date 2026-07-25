from __future__ import annotations

from pathlib import Path

from tmi_iqn.benchmark import benchmark_cpu
from tmi_iqn.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_bounded_cpu_benchmark_reports_all_pipeline_components():
    config = load_config(ROOT / "configs" / "smoke_test.yaml")
    config.update({"batch_size": 2, "cpu_threads": 2})
    result = benchmark_cpu(config, repetitions=2)
    assert result["device"] == "cpu"
    assert result["backend"]["cuda"] is False
    for name in (
        "environment_steps_per_second",
        "optimizer_updates_per_second",
        "action_inference_milliseconds",
        "risk_calculation_milliseconds",
        "logging_milliseconds_per_row",
        "rendering_milliseconds_per_frame",
    ):
        assert result[name] > 0.0
