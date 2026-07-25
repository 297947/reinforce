"""Run zero-learning policies on the validated TMI-IQN v2 training pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.config import load_config
from tmi_iqn.environment_audit import run_zero_learning_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tmi_iqn_v2.yaml"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/tmi_v2/zero_learning")
    )
    arguments = parser.parse_args()
    report = run_zero_learning_audit(load_config(arguments.config), arguments.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
