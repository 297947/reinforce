"""Evaluate a TMI-IQN checkpoint on configured maritime scenario suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.evaluation import evaluate_suite
from tmi_iqn.config import load_config
from tmi_iqn.scenarios import select_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario-set", default="all")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation"))
    parser.add_argument("--save-plots", action="store_true")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument(
        "--gate-config",
        type=Path,
        help="Optional scenario/randomization config used without changing checkpoint weights",
    )
    arguments = parser.parse_args()
    result = evaluate_suite(
        arguments.checkpoint,
        select_scenarios(arguments.scenario_set),
        arguments.episodes,
        arguments.output,
        save_plots=arguments.save_plots,
        save_video=arguments.save_video,
        language=arguments.language,
        gate_config=(
            None if arguments.gate_config is None else load_config(arguments.gate_config)
        ),
    )
    print(json.dumps({"method": result["method"], "scenarios": len(result["aggregates"])}, indent=2))


if __name__ == "__main__":
    main()
