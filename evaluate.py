"""Evaluate a TMI-IQN checkpoint on configured maritime scenario suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.evaluation import evaluate_suite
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
    arguments = parser.parse_args()
    result = evaluate_suite(
        arguments.checkpoint,
        select_scenarios(arguments.scenario_set),
        arguments.episodes,
        arguments.output,
        save_plots=arguments.save_plots,
        save_video=arguments.save_video,
        language=arguments.language,
    )
    print(json.dumps({"method": result["method"], "scenarios": len(result["aggregates"])}, indent=2))


if __name__ == "__main__":
    main()
