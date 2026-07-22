"""Run the minimal legacy environment and model CPU checks without training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.seeding import seed_everything
from marinenav_env.envs.marinenav_env import MarineNavEnv2
from policy.DQN_model import DQN_Policy
from policy.IQN_model import IQN_Policy


def run(config_path: Path) -> dict[str, object]:
    """Execute the legacy baseline smoke contract and return factual metadata."""

    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    with (ROOT / config["training_config"]).open("r", encoding="utf-8") as stream:
        training_config = json.load(stream)

    env = MarineNavEnv2(seed=seed)
    states, _, _ = env.reset()
    initial_state = np.asarray(states[0], dtype=np.float32)
    if initial_state.shape != (39,):
        raise AssertionError(f"legacy state shape is {initial_state.shape}, expected (39,)")
    for _ in range(int(config["smoke_steps"])):
        actions = [4 if not robot.deactivated else None for robot in env.robots]
        states, _, _, _ = env.step(actions)

    batch = torch.from_numpy(initial_state).unsqueeze(0)
    dqn = DQN_Policy.load(str(ROOT / config["dqn_checkpoint"]), device="cpu")
    iqn = IQN_Policy.load(str(ROOT / config["iqn_checkpoint"]), device="cpu")
    with torch.no_grad():
        dqn_values = dqn(batch)
        iqn_quantiles, taus = iqn(batch)
    if not torch.isfinite(dqn_values).all() or not torch.isfinite(iqn_quantiles).all():
        raise FloatingPointError("legacy model forward produced NaN or infinity")
    return {
        "mode": config["mode"],
        "training_use_iqn": bool(training_config["use_iqn"]),
        "robots": len(env.robots),
        "state_dimension": int(initial_state.size),
        "action_count": env.robots[0].compute_actions_dimension(),
        "rollout_steps": int(config["smoke_steps"]),
        "dqn_shape": list(dqn_values.shape),
        "iqn_shape": list(iqn_quantiles.shape),
        "tau_shape": list(taus.shape),
        "device": "cpu",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "acbr_siqn" / "baseline_legacy.json",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
