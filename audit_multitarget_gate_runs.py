"""Audit 20k/100k training artifacts without estimating missing results."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tmi_iqn.agent import build_agent
from tmi_iqn.checkpoint import load_checkpoint
from tmi_iqn.config import make_environment_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.replay import ReplayBuffer
from tmi_iqn.risk import TMIRiskTracker


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _finite_column(rows: list[dict[str, str]], name: str) -> bool:
    return bool(rows) and all(math.isfinite(float(row[name])) for row in rows)


def audit_run(run_directory: str | Path, expected_steps: int) -> dict[str, Any]:
    """Verify exact budget, finite learning, mechanism variation and reload."""

    run = Path(run_directory).resolve()
    checkpoint = run / "checkpoints" / "last.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = dict(payload["config"])
    environment = TMIEnv(make_environment_config(config), seed=int(config["seed"]))
    vectorizer = SceneVectorizer(config)
    agent = build_agent(config, vectorizer.state_dimension, environment.action_size)
    replay = ReplayBuffer(
        int(config["replay_capacity"]), vectorizer.state_dimension, int(config["seed"]) + 47
    )
    tracker = TMIRiskTracker(config)
    restored = load_checkpoint(checkpoint, agent, replay, tracker)
    episodes = _csv(run / "metrics" / "train_episodes.csv")
    updates = _csv(run / "metrics" / "train_updates.csv")
    risks = _csv(run / "metrics" / "risk_statistics.csv")
    families = Counter(row["scenario_family"] for row in episodes)
    required_multi = {"secondary_after_primary", "frequent_risk_ranking"}
    variation = {}
    for name in ("m_mean", "innovation_threat_h", "risk_R", "alpha_mean"):
        source = "m_mean" if name == "m_mean" else name
        values = np.asarray([float(row[source]) for row in risks], dtype=np.float64)
        variation[name] = {
            "minimum": float(values.min()) if values.size else float("nan"),
            "maximum": float(values.max()) if values.size else float("nan"),
            "nonconstant": bool(values.size >= 2 and np.ptp(values) > 1e-8),
        }
    response_values = [
        float(row["first_action_response_time"])
        for row in episodes
        if row.get("first_action_response_time") not in {None, "", "None"}
        and math.isfinite(float(row["first_action_response_time"]))
    ]
    step_log = run / "metrics" / "multitarget_steps.jsonl"
    logged_steps = 0
    secondary_observed = False
    switch_logged = False
    if step_log.is_file():
        with step_log.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                item = json.loads(line)
                logged_steps += 1
                secondary_observed = secondary_observed or any(
                    target.get("target_id") == "secondary" and target["target_mask"]
                    for target in item["targets"]
                )
                switch_logged = switch_logged or item["risk_target_switch_count"] > 0
    checks = {
        "exact_global_step": int(restored["global_step"]) == int(expected_steps),
        "checkpoint_reloaded": True,
        "loss_finite": _finite_column(updates, "loss"),
        "td_error_finite": _finite_column(updates, "mean_abs_td_error"),
        "gradient_norm_finite": _finite_column(updates, "gradient_norm"),
        "mechanism_nonconstant": all(item["nonconstant"] for item in variation.values()),
        "new_multitarget_families_sampled": required_multi.issubset(families),
        "secondary_target_observed": secondary_observed,
        "risk_switch_logged": switch_logged,
        "response_time_recorded": bool(response_values),
        "checkpoint_tensors_finite": all(
            not isinstance(value, torch.Tensor) or bool(torch.isfinite(value).all())
            for block in (restored["agent"]["online"], restored["agent"]["target"])
            for value in block.values()
        ),
    }
    return {
        "run_directory": str(run),
        "method": config["method"],
        "risk_variant": config["risk_variant"],
        "seed": config["seed"],
        "expected_steps": expected_steps,
        "global_step": restored["global_step"],
        "episodes": len(episodes),
        "updates": len(updates),
        "family_counts": dict(families),
        "mechanism_variation": variation,
        "response_time_count": len(response_values),
        "multitarget_step_rows": logged_steps,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="EXPECTED_STEPS=path/to/run",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    reports = []
    for item in arguments.run:
        steps, separator, path = item.partition("=")
        if not separator:
            raise ValueError("--run must use EXPECTED_STEPS=PATH")
        reports.append(audit_run(path, int(steps)))
    payload = {"runs": reports, "all_passed": all(item["passed"] for item in reports)}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True))


if __name__ == "__main__":
    main()
