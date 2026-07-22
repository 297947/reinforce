"""Run the budget-exact automatic Phase 7 orchestrator on CPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.training.experiment_runner import Phase7ExperimentRunner
from acbr_siqn.utils.config import load_config


def run(config_path: Path) -> dict[str, object]:
    config = load_config(config_path)
    total = int(config["training"]["experiment"]["total_environment_steps"])
    midpoint = max(1, total // 2 - 1)
    with TemporaryDirectory(prefix="acbr_phase7_experiment_") as directory:
        output = Path(directory)
        first = Phase7ExperimentRunner(config, output, device="cpu").run(
            stop_environment_steps=midpoint
        )
        resumed = Phase7ExperimentRunner(config, output, device="cpu").run(
            resume_checkpoint=first.final_checkpoint_path
        )
        manifest = json.loads(
            (output / "manifest.json").read_text(encoding="utf-8")
        )
        event_count = len(
            (output / config["logging"]["event_log"])
            .read_text(encoding="utf-8")
            .splitlines()
        )
        return {
            "mode": config["mode"],
            "device": "cpu",
            "requested_environment_steps": total,
            "actual_environment_steps": resumed.environment_steps,
            "budget_exact": resumed.environment_steps == total,
            "mid_episode_resume_exercised": midpoint
            % int(config["environment"]["max_episode_steps"])
            != 0,
            "checkpoint_count": resumed.checkpoint_count,
            "evaluation_count": resumed.evaluation_count,
            "optimizer_steps": resumed.optimizer_steps,
            "event_count": event_count,
            "manifest_status": manifest["status"],
            "belief_features_enter_learned_heads": (
                resumed.final_checkpoint_id.startswith("sha256:")
                and config["observation"]["learned_belief_features"]["enabled"]
            ),
            "trained_for_scientific_result": False,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "acbr_siqn" / "phase7_experiment_smoke.json",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
