"""Generate diagnostic or aligned-method figures for the multi-target gate."""

from __future__ import annotations

import argparse
from pathlib import Path

from tmi_iqn.multitarget_plots import (
    plot_diagnostic_report,
    plot_method_comparison,
    plot_training_family_comparison,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-report", type=Path)
    parser.add_argument(
        "--method-report",
        action="append",
        default=[],
        help="METHOD=path/to/frozen_multitarget_diagnostics.json",
    )
    parser.add_argument(
        "--training-run",
        action="append",
        default=[],
        help="METHOD=path/to/training/run",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    produced = []
    if arguments.diagnostic_report is not None:
        produced.extend(
            plot_diagnostic_report(arguments.diagnostic_report, arguments.output)
        )
    if arguments.method_report:
        reports = {}
        for item in arguments.method_report:
            method, separator, path = item.partition("=")
            if not separator:
                raise ValueError("--method-report must use METHOD=PATH")
            reports[method] = Path(path)
        produced.extend(plot_method_comparison(reports, arguments.output))
    if arguments.training_run:
        runs = {}
        for item in arguments.training_run:
            method, separator, path = item.partition("=")
            if not separator:
                raise ValueError("--training-run must use METHOD=PATH")
            runs[method] = Path(path)
        produced.extend(plot_training_family_comparison(runs, arguments.output))
    print("\n".join(str(path.resolve()) for path in produced))


if __name__ == "__main__":
    main()
