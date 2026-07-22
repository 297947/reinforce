"""Deterministic Phase 2 test data collection helpers."""

from __future__ import annotations

from typing import Any

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.training.replay_buffer import Transition


def collect_transitions(
    config: dict[str, Any], count: int
) -> tuple[ACBREnv, list[Transition]]:
    """Collect real environment transitions without training or predicted risk."""

    env = ACBREnv(config, seed=int(config["training"]["seed"]))
    observation, _ = env.reset(seed=int(config["training"]["seed"]))
    transitions: list[Transition] = []
    while len(transitions) < count:
        action = (len(transitions) + env.action_space.neutral_index) % env.action_size
        result = env.step(action)
        transitions.append(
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
    return env, transitions
