"""Run a short CPU-only Phase 1 environment rollout without training."""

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


def run(config_path: Path, steps: int) -> dict[str, object]:
    """Execute a finite Phase 1 rollout and report its interface metadata."""

    env = ACBREnv.from_config_file(config_path)
    observation, _ = env.reset(seed=env.seed)
    completed_steps = 0
    result = None
    for step_index in range(steps):
        requested_action = (
            env.action_space.neutral_index
            if step_index < 2
            else (step_index % env.action_size)
        )
        result = env.step(requested_action)
        completed_steps += 1
        if not np.isfinite(result.navigation_reward) or not np.isfinite(
            result.actual_safety_cost
        ):
            raise FloatingPointError("Phase 1 rollout produced NaN or infinity")
        if result.terminated or result.truncated:
            break
    if result is None:
        raise ValueError("steps must be positive")
    return {
        "mode": env.config["mode"],
        "learned_ownships": env.learned_ownship_count,
        "independent_targets": len(env.targets),
        "action_count": env.action_size,
        "initial_visible_targets": len(observation.targets),
        "rollout_steps": completed_steps,
        "terminated": result.terminated,
        "truncated": result.truncated,
        "signals": [
            "navigation_reward",
            "actual_safety_cost",
            "colregs_violation_score",
        ],
        "device": "cpu",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "acbr_siqn" / "phase1_single_ego.json",
    )
    parser.add_argument("--steps", type=int, default=20)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config, arguments.steps), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
