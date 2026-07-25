"""Aggregate persisted method reports and generate paper-ready comparison figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tmi_iqn.visualization import plot_method_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=Path("runs"))
    parser.add_argument("--scenario-set", default="all")
    parser.add_argument("--output", type=Path, default=Path("reports/comparison"))
    arguments = parser.parse_args()
    rows: list[dict[str, str]] = []
    for path in arguments.experiment_root.rglob("test_summary.csv"):
        with path.open("r", encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if arguments.scenario_set != "all":
        rows = [
            row for row in rows
            if row.get("category") == arguments.scenario_set
            or row.get("scenario") == arguments.scenario_set
        ]
    if not rows:
        raise SystemExit("no matching test_summary.csv reports were found")

    by_method: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    for method, subset in by_method.items():
        conventional = [float(row.get("success_mean", "nan")) for row in subset if row.get("category") == "conventional"]
        unseen = [float(row.get("success_mean", "nan")) for row in subset if row.get("category") == "unseen"]
        far = [float(row.get("path_length_mean", "nan")) for row in subset if row.get("category") == "far_anomaly"]
        stable = [float(row.get("path_length_mean", "nan")) for row in subset if row.get("scenario") == "stable_multi_target"]
        unseen_drop = np.nanmean(conventional) - np.nanmean(unseen) if conventional and unseen else float("nan")
        far_increase = (
            (np.nanmean(far) - np.nanmean(stable)) / max(np.nanmean(stable), 1e-9)
            if far and stable else float("nan")
        )
        for row in subset:
            row["unseen_performance_drop"] = str(unseen_drop)
            row["relative_path_length_increase"] = str(far_increase)
    arguments.output.mkdir(parents=True, exist_ok=True)
    figures = plot_method_comparison(rows, arguments.output)
    (arguments.output / "comparison.json").write_text(
        json.dumps({"methods": sorted(by_method), "rows": rows, "figures": [str(item) for item in figures]}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"methods": sorted(by_method), "figures": [str(item) for item in figures]}, indent=2))


if __name__ == "__main__":
    main()
