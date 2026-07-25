"""Generate the validated TMI-IQN v2 training-scenario manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.config import load_config
from tmi_iqn.scenario_audit import run_scenario_sampling_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tmi_iqn_v2.yaml"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/tmi_v2/scenario_audit")
    )
    parser.add_argument("--samples", type=int)
    arguments = parser.parse_args()
    report = run_scenario_sampling_audit(
        load_config(arguments.config), arguments.output, arguments.samples
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
