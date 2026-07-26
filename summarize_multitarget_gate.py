"""Build one machine-readable summary of the completed multi-target training gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from tmi_iqn.logging import git_value


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [float("nan"), float("nan")]
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [center - margin, center + margin]


def _continuous(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = [float(row["metrics"][key]) for row in rows]
    finite = [value for value in values if math.isfinite(value)]
    return {
        "mean": mean(finite) if finite else float("nan"),
        "sample_std": stdev(finite) if len(finite) >= 2 else float("nan"),
        "finite_count": len(finite),
    }


def _diagnostic_summary(path: Path) -> dict[str, Any]:
    payload = _read_json(path)
    families = {}
    for family in ("frequent_risk_ranking", "secondary_after_primary"):
        rows = [
            row
            for row in payload["per_episode"]
            if row["family"] == family
            and row["validation"]["potential_conflict"]
            and row["validation"]["solvable"]
            and not row["validation"]["invalid_geometry"]
        ]
        count = len(rows)
        collision_count = sum(bool(row["metrics"]["collision"]) for row in rows)
        success_count = sum(bool(row["metrics"]["success"]) for row in rows)
        family_report = payload["families"][family]
        families[family] = {
            "episodes": count,
            "collision_rate": collision_count / count,
            "collision_rate_wilson_95": _wilson(collision_count, count),
            "success_rate": success_count / count,
            "success_rate_wilson_95": _wilson(success_count, count),
            "safety_domain_intrusion_rate": _continuous(
                rows, "safety_domain_intrusion_rate"
            ),
            "minimum_distance": _continuous(rows, "minimum_distance"),
            "post_maneuver_minimum_distance": _continuous(
                rows, "post_maneuver_minimum_distance"
            ),
            "path_length": _continuous(rows, "path_length"),
            "navigation_time": _continuous(rows, "navigation_time"),
            "effective_response_time": _continuous(
                rows, "effective_response_time"
            ),
            "risk_target_switch_count": _continuous(
                rows, "risk_target_switch_count"
            ),
            "action_switch_count": _continuous(rows, "action_switch_count"),
            "action_oscillation_rate": _continuous(
                rows, "action_oscillation_rate"
            ),
            "collision_target_counts": family_report["valid_and_solvable"][
                "collision_target_counts"
            ],
            "successful_threat_handoff_rate": family_report[
                "successful_threat_handoff_rate"
            ],
            "main_risk_switch_delay": family_report["main_risk_switch_delay"],
            "unnecessary_action_switch_rate": family_report[
                "unnecessary_action_switch_rate"
            ],
        }
    return {
        "checkpoint": payload["checkpoint"],
        "checkpoint_sha256": payload["checkpoint_sha256"],
        "episodes_per_family": payload["episodes_per_family"],
        "families": families,
    }


def _final_fixed_suite(run: Path) -> dict[str, Any]:
    with (run / "metrics" / "evaluations.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    row = max(rows, key=lambda item: int(item["global_step"]))
    overall = {
        key: (int(value) if key in {"episode", "global_step", "episodes"} else float(value))
        for key, value in row.items()
    }
    with (run / "metrics" / "evaluation_by_family.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        family_rows = [
            item
            for item in csv.DictReader(stream)
            if int(item["global_step"]) == overall["global_step"]
        ]
    return {
        "overall": overall,
        "by_family": {
            item["scenario_family"]: {
                key: float(value)
                for key, value in item.items()
                if key not in {"scenario_family"} and value
            }
            for item in family_rows
        },
    }


def _risk_action_effect(run: Path) -> dict[str, Any]:
    path = run / "metrics" / "multitarget_steps.jsonl"
    examined = 0
    changed = 0
    selected_tail_argmax = 0
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            full = row.get("full_distribution_mean_q")
            tail = row.get("lower_tail_q")
            if not full or not tail:
                continue
            examined += 1
            full_best = max(range(len(full)), key=lambda index: full[index])
            tail_best = max(range(len(tail)), key=lambda index: tail[index])
            changed += int(full_best != tail_best)
            selected_tail_argmax += int(int(row["selected_action"]) == tail_best)
    return {
        "examined_steps": examined,
        "tail_argmax_differs_from_full_mean_count": changed,
        "tail_argmax_differs_from_full_mean_rate": changed / max(examined, 1),
        "selected_action_matches_tail_argmax_rate": selected_tail_argmax
        / max(examined, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("runs/multitarget_training_gate")
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    root = arguments.root.resolve()
    diagnostics = {
        "old_500k": root / "old_checkpoint_diagnostics/reports/frozen_multitarget_diagnostics.json",
        "tmi_050031": root / "gate_diagnostics/tmi_iqn_050031/reports/frozen_multitarget_diagnostics.json",
        "tmi_100000": root / "gate_diagnostics/tmi_iqn_100000/reports/frozen_multitarget_diagnostics.json",
        "los_050005": root / "gate_diagnostics/los_iqn_050005/reports/frozen_multitarget_diagnostics.json",
        "los_100000": root / "gate_diagnostics/los_iqn_100000/reports/frozen_multitarget_diagnostics.json",
        "speed_050024": root / "gate_diagnostics/speed_magnitude_iqn_050024/reports/frozen_multitarget_diagnostics.json",
        "speed_100000": root / "gate_diagnostics/speed_magnitude_iqn_100000/reports/frozen_multitarget_diagnostics.json",
    }
    training_runs = {
        "tmi": root / "gate_100k/tmi_iqn",
        "los": root / "gate_100k/los_iqn",
        "speed_magnitude": root / "gate_100k/speed_magnitude_iqn",
    }
    safe_change = {
        method: _read_json(root / path / "safe_change_gate.json")
        for method, path in {
            "tmi": "gate_diagnostics/safe_change_tmi_100000",
            "los": "gate_diagnostics/safe_change_los_100000",
            "speed_magnitude": "gate_diagnostics/safe_change_speed_100000",
        }.items()
    }
    scenario_audit = _read_json(
        root / "scenario_audit/reports/multitarget_scenario_sampling_audit.json"
    )
    smoke = _read_json(root / "smoke_20k/reports/smoke_audit.json")
    training_audits = {
        method: _read_json(root / f"gate_100k/reports/{filename}")
        for method, filename in {
            "tmi": "tmi_iqn_training_audit.json",
            "los": "los_iqn_training_audit.json",
            "speed_magnitude": "speed_magnitude_training_audit.json",
        }.items()
    }
    diagnostic_summaries = {
        label: _diagnostic_summary(path) for label, path in diagnostics.items()
    }
    fixed_suite = {
        method: _final_fixed_suite(path) for method, path in training_runs.items()
    }
    risk_action_effect = {
        method: _risk_action_effect(path) for method, path in training_runs.items()
    }
    tmi = diagnostic_summaries["tmi_100000"]["families"]
    los = diagnostic_summaries["los_100000"]["families"]
    old = diagnostic_summaries["old_500k"]["families"]
    gate_checks = {
        "scenario_sampling_passed": bool(scenario_audit["thresholds_passed"]),
        "smoke_20k_passed": bool(smoke["all_passed"]),
        "all_100k_training_artifacts_passed": all(
            report["all_passed"] for report in training_audits.values()
        ),
        "tmi_not_worse_than_los_on_dangerous_mutation": (
            fixed_suite["tmi"]["by_family"]["dangerous_single_mutation"][
                "collision_rate"
            ]
            <= fixed_suite["los"]["by_family"]["dangerous_single_mutation"][
                "collision_rate"
            ]
        ),
        "tmi_not_worse_than_los_on_multitarget_collision": all(
            tmi[family]["collision_rate"] <= los[family]["collision_rate"]
            for family in tmi
        ),
        "tmi_better_than_old_500k_on_multitarget_collision": all(
            tmi[family]["collision_rate"] < old[family]["collision_rate"]
            for family in tmi
        ),
        "tmi_safe_change_not_over_conservative": safe_change["tmi"][
            "over_avoidance_rate"
        ]
        == 0.0,
        "speed_magnitude_not_equivalent_to_tmi": any(
            abs(
                diagnostic_summaries["speed_100000"]["families"][family][
                    "collision_rate"
                ]
                - tmi[family]["collision_rate"]
            )
            > 0.01
            for family in tmi
        ),
        "tmi_tail_risk_changes_action_ranking": risk_action_effect["tmi"][
            "tail_argmax_differs_from_full_mean_count"
        ]
        > 0,
    }
    report = {
        "git_commit": git_value(["rev-parse", "HEAD"]),
        "git_branch": git_value(["branch", "--show-current"]),
        "scenario_audit": scenario_audit,
        "cpu_benchmark": _read_json(root / "cpu_benchmark/benchmark.json"),
        "smoke_20k": smoke,
        "training_audits": training_audits,
        "fixed_suite_final": fixed_suite,
        "risk_action_effect": risk_action_effect,
        "safe_change_final": safe_change,
        "randomized_multitarget_diagnostics": diagnostic_summaries,
        "gate_checks": gate_checks,
        "all_gate_conditions_passed": all(gate_checks.values()),
        "selected_conclusion": "C",
        "allow_new_500k_training": False,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "gate_checks": gate_checks,
                "all_gate_conditions_passed": report["all_gate_conditions_passed"],
                "selected_conclusion": report["selected_conclusion"],
                "allow_new_500k_training": report["allow_new_500k_training"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
