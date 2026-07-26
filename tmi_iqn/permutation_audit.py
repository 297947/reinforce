"""Read-only target-slot permutation diagnostics for frozen TMI checkpoints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tmi_iqn.environment import TMIEnv
from tmi_iqn.evaluation import ScenarioEvaluator
from tmi_iqn.risk import TMIRiskTracker
from tmi_iqn.scenarios import (
    apply_scenario,
    materialize_scenario,
    scenario_catalog,
)


AUDIT_FAMILIES = ("frequent_risk_ranking", "secondary_after_primary")


def audit_checkpoint_target_permutation(
    checkpoint: str | Path,
    episodes_per_family: int = 50,
    seed_start: int = 610000,
) -> dict[str, Any]:
    """Measure output changes caused only by reversing aligned target rows."""

    if episodes_per_family <= 0:
        raise ValueError("episodes_per_family must be positive")
    evaluator = ScenarioEvaluator(checkpoint)
    catalog = {item.scenario_id: item for item in scenario_catalog()}
    action_changes = 0
    compared_steps = 0
    maximum_q_deltas: list[float] = []
    top_two_gaps: list[float] = []
    family_results: dict[str, dict[str, float | int]] = {}

    for family_index, family in enumerate(AUDIT_FAMILIES):
        family_changes = 0
        family_steps = 0
        for episode in range(episodes_per_family):
            seed = int(seed_start + family_index * 10000 + episode)
            scenario = materialize_scenario(
                catalog[family], seed, evaluator.config
            )
            environment = TMIEnv(
                apply_scenario(evaluator.environment_config, scenario),
                seed=seed,
            )
            tracker = TMIRiskTracker(evaluator.config)
            observation, _ = environment.reset(seed=seed)
            risk = tracker.evaluate(observation)
            for _ in range(scenario.max_steps):
                state = evaluator.vectorizer.encode(observation)
                action, values = evaluator.agent.select_action(
                    state, risk.alpha, epsilon=0.0
                )
                if len(observation.targets) >= 2:
                    permuted = replace(
                        observation,
                        targets=tuple(reversed(observation.targets)),
                        target_history=tuple(
                            reversed(observation.target_history)
                        ),
                        encounters=tuple(reversed(observation.encounters)),
                        belief_summaries=tuple(
                            reversed(observation.belief_summaries)
                        ),
                    )
                    permuted_action, permuted_values = (
                        evaluator.agent.select_action(
                            evaluator.vectorizer.encode(permuted),
                            risk.alpha,
                            epsilon=0.0,
                        )
                    )
                    changed = int(action != permuted_action)
                    action_changes += changed
                    family_changes += changed
                    compared_steps += 1
                    family_steps += 1
                    maximum_q_deltas.append(
                        float(np.max(np.abs(values - permuted_values)))
                    )
                    ordered = np.sort(values)
                    top_two_gaps.append(float(ordered[-1] - ordered[-2]))
                result = environment.step(action)
                observation = result.observation
                risk = tracker.evaluate(observation)
                if result.terminated or result.truncated:
                    break
        family_results[family] = {
            "compared_steps": family_steps,
            "greedy_action_changes": family_changes,
            "greedy_action_change_rate": family_changes
            / max(family_steps, 1),
        }

    return {
        "checkpoint": str(Path(checkpoint).resolve()),
        "training_seed": int(evaluator.config["seed"]),
        "model_architecture_version": int(
            evaluator.agent.online.architecture_version
        ),
        "episodes_per_family": int(episodes_per_family),
        "seed_start": int(seed_start),
        "compared_steps": compared_steps,
        "greedy_action_changes": action_changes,
        "greedy_action_change_rate": action_changes / max(compared_steps, 1),
        "median_maximum_absolute_q_delta": float(
            np.median(maximum_q_deltas)
        ),
        "p95_maximum_absolute_q_delta": float(
            np.quantile(maximum_q_deltas, 0.95)
        ),
        "median_top_two_action_gap": float(np.median(top_two_gaps)),
        "families": family_results,
    }


def audit_checkpoints(
    checkpoints: Sequence[str | Path],
    episodes_per_family: int = 50,
    seed_start: int = 610000,
) -> dict[str, Any]:
    """Audit several independently trained checkpoints with identical seeds."""

    if not checkpoints:
        raise ValueError("at least one checkpoint is required")
    return {
        "audit": "target_slot_permutation",
        "physical_state_change": False,
        "permutation": "reverse all aligned target rows",
        "results": [
            audit_checkpoint_target_permutation(
                checkpoint,
                episodes_per_family=episodes_per_family,
                seed_start=seed_start,
            )
            for checkpoint in checkpoints
        ],
    }
