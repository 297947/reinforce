"""Run Phase 4 future prediction and all-action short-term risk on CPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.risk.short_term_risk import ShortTermRiskEvaluator
from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.seeding import seed_everything


def run(config_path: Path) -> dict[str, object]:
    """Evaluate finite reproducible `G_H(s,a)` for every configured action."""

    config = load_config(config_path)
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    env = ACBREnv(config, seed=seed)
    observation, _ = env.reset(seed=seed)
    evaluator = ShortTermRiskEvaluator(config)
    estimates = evaluator.evaluate_all(observation, seed=seed)
    repeated = evaluator.evaluate_all(observation, seed=seed)
    if len(estimates) != 15:
        raise RuntimeError("Phase 4 smoke did not evaluate all fifteen actions")
    for estimate, duplicate in zip(estimates, repeated):
        if not np.array_equal(estimate.cost_samples, duplicate.cost_samples):
            raise RuntimeError("Phase 4 common-random-number run is not reproducible")
        if not np.isfinite(estimate.cost_samples).all():
            raise FloatingPointError("Phase 4 cost distribution is not finite")
    cvars = np.asarray([item.upper_tail_cvar for item in estimates])
    probabilities = np.asarray(
        [item.predicted_collision_probability for item in estimates]
    )
    if np.ptp(cvars) <= 0.0:
        raise RuntimeError("Phase 4 smoke candidate risks are degenerate")
    return {
        "mode": config["mode"],
        "device": "cpu",
        "candidate_actions": len(estimates),
        "trajectory_samples_per_action": int(estimates[0].cost_samples.size),
        "horizon_steps": int(config["prediction"]["horizon_steps"]),
        "upper_tail_beta": float(config["short_term_risk"]["upper_tail_beta"]),
        "common_random_numbers_reproducible": True,
        "candidate_risks_non_degenerate": True,
        "collision_probabilities_finite": bool(np.isfinite(probabilities).all()),
        "action_conditioned_transition": bool(
            config["belief"]["action_conditioned_transition"]
        ),
        "safety_gate_enabled": bool(config["safety_gate"]["enabled"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT
        / "config"
        / "acbr_siqn"
        / "phase4_short_term_risk.json",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
