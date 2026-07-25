"""Run or resume an exact-budget Phase 7 ACBR-SIQN experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.training.experiment_runner import Phase7ExperimentRunner
from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.progress import TerminalProgress


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "acbr_siqn" / "phase7_research_template.json",
    )
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--residual-artifact", type=Path)
    parser.add_argument("--stop-environment-steps", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--allow-budget-extension",
        action="store_true",
        help="allow resuming when only total environment budget increases",
    )
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    configured_steps = int(config["training"]["experiment"]["total_environment_steps"])
    progress_total = (
        configured_steps
        if arguments.stop_environment_steps is None
        else max(1, int(arguments.stop_environment_steps))
    )
    progress = TerminalProgress(progress_total, "Phase 7 training")
    progress.update(0, force=True)
    runner = Phase7ExperimentRunner(
        config,
        output_directory=arguments.output_directory,
        device=arguments.device,
        progress_callback=lambda current, total, stage: progress.update(current),
    )
    try:
        result = runner.run(
            resume_checkpoint=arguments.resume,
            residual_artifact=arguments.residual_artifact,
            stop_environment_steps=arguments.stop_environment_steps,
            allow_budget_extension=arguments.allow_budget_extension,
        )
    finally:
        progress.close(runner.runner.environment_steps)
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
