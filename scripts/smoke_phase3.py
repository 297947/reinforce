"""Run the Phase 3 open-set maneuver belief path on CPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.belief.mode_definitions import ALL_MODES
from acbr_siqn.belief.mode_filters import student_t_log_likelihood
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.seeding import seed_everything


def run(config_path: Path, steps: int) -> dict[str, object]:
    """Run finite posterior updates and one model forward on CPU."""

    config = load_config(config_path)
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    env = ACBREnv(config, seed=seed)
    observation, _ = env.reset(seed=seed)
    completed_steps = 0
    summaries_seen = 0
    for _ in range(steps):
        result = env.step(7)
        observation = result.observation
        completed_steps += 1
        summaries_seen += len(observation.belief_summaries)
        for belief in observation.belief_summaries:
            probabilities = np.asarray(
                [belief.mode_probabilities[mode] for mode in ALL_MODES]
            )
            covariance = np.asarray(belief.state_covariance)
            if not np.isfinite(probabilities).all() or not np.isclose(
                probabilities.sum(), 1.0
            ):
                raise FloatingPointError("Phase 3 posterior is invalid")
            if np.linalg.eigvalsh(covariance).min() < -1.0e-9:
                raise FloatingPointError("Phase 3 covariance is not PSD")
        if result.terminated or result.truncated:
            observation, _ = env.reset()

    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    task_q = policy.task_values(tensorizer.batch([observation]))
    unknown_log_likelihood = student_t_log_likelihood(
        np.array([10.0, -8.0, 5.0, -4.0]),
        np.eye(4),
        float(config["belief"]["student_t_degrees_of_freedom"]),
    )
    if not task_q.isfinite().all() or not np.isfinite(unknown_log_likelihood):
        raise FloatingPointError("Phase 3 CPU smoke produced NaN or infinity")
    return {
        "mode": config["mode"],
        "device": "cpu",
        "rollout_steps": completed_steps,
        "belief_summaries_seen": summaries_seen,
        "mode_count": len(ALL_MODES),
        "posterior_normalized": True,
        "covariance_psd": True,
        "student_t_unknown_finite": True,
        "task_q_shape": list(task_q.shape),
        "prediction_enabled": bool(config["prediction"]["enabled"]),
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
        / "phase3_open_set_belief.json",
    )
    parser.add_argument("--steps", type=int, default=20)
    arguments = parser.parse_args()
    if arguments.steps <= 0:
        parser.error("--steps must be positive")
    print(json.dumps(run(arguments.config, arguments.steps), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
