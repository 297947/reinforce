"""Collect real Phase 1 transitions and run one Phase 2 CPU update per head."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.training.checkpointing import load_checkpoint, save_checkpoint
from acbr_siqn.training.replay_buffer import ReplayBuffer, Transition
from acbr_siqn.training.trainer import Phase2Trainer
from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.seeding import seed_everything


def run(config_path: Path) -> dict[str, object]:
    """Run collection, task update, safety update, and checkpoint roundtrip."""

    config = load_config(config_path)
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    env = ACBREnv(config, seed=seed)
    observation, _ = env.reset(seed=seed)
    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    trainer = Phase2Trainer(config, policy, tensorizer, device="cpu")
    replay = ReplayBuffer(
        capacity=int(config["training"]["replay_capacity"]),
        batch_size=int(config["training"]["batch_size"]),
        seed=seed,
    )

    while len(replay) < int(config["training"]["smoke_collection_steps"]):
        action = trainer.select_action(observation, epsilon=0.1)
        result = env.step(action)
        replay.add(
            Transition(
                observation=observation,
                action=action,
                navigation_reward=result.navigation_reward,
                actual_safety_cost=result.actual_safety_cost,
                next_observation=result.observation,
                terminated=result.terminated,
                truncated=result.truncated,
                colregs_score=result.info.colregs_violation_score,
                behavior_family="phase2_smoke_scripted",
            )
        )
        if result.terminated or result.truncated:
            observation, _ = env.reset()
        else:
            observation = result.observation

    losses = trainer.update_from_replay(replay)
    if not math.isfinite(losses.task_loss) or not math.isfinite(losses.safety_loss):
        raise FloatingPointError("Phase 2 optimizer smoke produced a non-finite loss")

    with tempfile.TemporaryDirectory(prefix="acbr_phase2_") as temporary_directory:
        checkpoint = Path(temporary_directory) / "phase2.pt"
        save_checkpoint(
            checkpoint,
            trainer.policy,
            trainer.target_policy,
            trainer.optimizer,
            resolved_config=config,
            random_seed=seed,
            training_step=trainer.training_step,
        )
        metadata = load_checkpoint(
            checkpoint,
            trainer.policy,
            trainer.target_policy,
            trainer.optimizer,
        )

    embedding = trainer.policy.encode(tensorizer.batch([observation]))
    cvar, taus = trainer.policy.safety_head.upper_tail_cvar(
        embedding,
        beta=float(config["safety_iqn"]["upper_tail_beta"]),
        num_tau=int(config["safety_iqn"]["evaluation_num_tau"]),
    )
    if not cvar.isfinite().all() or not taus.isfinite().all():
        raise FloatingPointError("upper-tail safety evaluation produced NaN or infinity")
    return {
        "mode": config["mode"],
        "device": "cpu",
        "replay_transitions": len(replay),
        "task_update": True,
        "safety_update": True,
        "checkpoint_roundtrip": metadata["training_step"] == trainer.training_step,
        "task_q_shape": [1, int(config["task_network"]["action_count"])],
        "safety_quantile_shape": [
            1,
            int(config["safety_iqn"]["default_num_tau"]),
            int(config["task_network"]["action_count"]),
        ],
        "upper_tail_tau_interval": [
            float(config["safety_iqn"]["upper_tail_beta"]),
            1.0,
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "acbr_siqn" / "phase2_safety_iqn.json",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
