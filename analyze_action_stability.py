"""Analyze frozen multi-target traces using pre-registered stability metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.action_stability import StabilitySource, analyze_stability_gate


def _source(value: str) -> StabilitySource:
    label, separator, directory = value.partition("=")
    method, colon, seed = label.rpartition(":")
    if not separator or not colon or not method or not seed:
        raise argparse.ArgumentTypeError("source must use METHOD:SEED=DIRECTORY")
    return StabilitySource(method, int(seed), Path(directory))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/multitarget_action_stability_gate.yaml"),
    )
    parser.add_argument("--source", action="append", type=_source, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = analyze_stability_gate(arguments.source, arguments.config)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output.resolve()),
                "integrity_checks": result["integrity_checks"],
                "additional_seed_training_authorized": result[
                    "additional_seed_training_authorized"
                ],
                "performance_checks": result["performance_checks"],
                "performance_gate_passed": result["performance_gate_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
