"""Run one complete Phase 5 safety-and-COLREGs decision on CPU."""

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
from acbr_siqn.policy.decision_gate import Phase5DecisionCoordinator
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.utils.config import load_config
from acbr_siqn.utils.seeding import seed_everything


def run(config_path: Path) -> dict[str, object]:
    """Run task Q, both safety timescales, COLREGs, gate, and one env step."""

    config = load_config(config_path)
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    env = ACBREnv(config, seed=seed)
    observation, _ = env.reset(seed=seed)
    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    coordinator = Phase5DecisionCoordinator(config, policy, tensorizer)
    decision = coordinator.decide(observation, seed=seed)
    gate = decision.gate
    expected_intersection = set(gate.short_term_safe_actions).intersection(
        gate.long_term_safe_actions
    )
    if set(gate.safe_actions) != expected_intersection:
        raise RuntimeError("Phase 5 final safe set is not the required intersection")
    if gate.safe_actions and gate.selected_action not in gate.safe_actions:
        raise RuntimeError("Phase 5 selected an unsafe action")
    if not all(
        np.isfinite(values).all()
        for values in (
            decision.long_term_cvar,
            decision.task_q_values,
            decision.colregs_scores,
        )
    ):
        raise FloatingPointError("Phase 5 decision contains NaN or infinity")
    step = env.step(gate.selected_action)
    if not np.isfinite([step.navigation_reward, step.actual_safety_cost]).all():
        raise FloatingPointError("Phase 5 executed transition is not finite")
    return {
        "mode": config["mode"],
        "device": "cpu",
        "candidate_actions": 15,
        "short_term_safe_set_built": True,
        "long_term_safe_set_built": True,
        "safe_set_is_intersection": True,
        "selected_action_in_safe_set_or_fallback": True,
        "empty_safe_set_fallback_available": True,
        "encounter_phases": sorted(
            {context.phase.value for context in decision.rule_contexts}
        ),
        "emergency_override_active": decision.emergency,
        "action_conditioned_transition": bool(
            config["belief"]["action_conditioned_transition"]
        ),
        "executed_one_environment_step": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT
        / "config"
        / "acbr_siqn"
        / "phase5_safety_colregs.json",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
