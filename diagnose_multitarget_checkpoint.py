"""Run read-only randomized multi-target diagnostics on the old 500k checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.config import load_config
from tmi_iqn.multitarget_diagnostics import run_frozen_multitarget_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/formal_500k_tmi_seed2026/checkpoints/last.pt"),
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/multitarget_gate_100k.yaml")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/multitarget_training_gate/old_checkpoint_diagnostics"),
    )
    parser.add_argument("--episodes-per-family", type=int, default=300)
    parser.add_argument(
        "--validation-cache",
        type=Path,
        help="Reuse method-independent per-seed danger/solvability evidence",
    )
    arguments = parser.parse_args()
    result = run_frozen_multitarget_diagnostics(
        arguments.checkpoint,
        load_config(arguments.config),
        arguments.output,
        arguments.episodes_per_family,
        arguments.validation_cache,
    )
    print(
        json.dumps(
            {
                "checkpoint": result["checkpoint"],
                "episodes_per_family": result["episodes_per_family"],
                "families": result["families"],
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=True,
        )
    )


if __name__ == "__main__":
    main()
