"""Generate the validated TMI-IQN v2 training-scenario manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.config import load_config
from tmi_iqn.scenario_audit import (
    finalize_existing_audit_provenance,
    run_scenario_sampling_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tmi_iqn_v2.yaml"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/tmi_v2/scenario_audit")
    )
    parser.add_argument("--samples", type=int)
    parser.add_argument(
        "--finalize-existing",
        action="store_true",
        help="attach resolved config and Git provenance without rerunning the audit",
    )
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    report = (
        finalize_existing_audit_provenance(config, arguments.output)
        if arguments.finalize_existing
        else run_scenario_sampling_audit(config, arguments.output, arguments.samples)
    )
    printable = (
        {
            "sample_count": report["sample_count"],
            "git_commit": report["git_commit"],
            "git_branch": report["git_branch"],
            "thresholds_passed": report["thresholds_passed"],
        }
        if arguments.finalize_existing
        else report
    )
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
