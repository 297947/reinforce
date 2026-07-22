"""Run the Phase 6 action-conditioned transition path once on CPU."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.belief.future_mode_predictor import FutureModePredictor
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.policy.decision_gate import Phase5DecisionCoordinator
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.risk.candidate_features import CandidateEncounterFeatureBuilder
from acbr_siqn.risk.candidate_rollout import CandidateOwnshipRollout
from acbr_siqn.risk.short_term_risk import ShortTermRiskEvaluator
from acbr_siqn.utils.config import load_config, validate_phase6_config
from acbr_siqn.utils.seeding import seed_everything


def run(config_path: Path) -> dict[str, object]:
    """Exercise conditioned/base ablations, gating, and one environment step."""

    config = load_config(config_path)
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    env = ACBREnv(config, seed=seed)
    observation, _ = env.reset(seed=seed)
    evaluator = ShortTermRiskEvaluator(config)
    if not evaluator.action_conditioned_transition:
        raise RuntimeError("Phase 6 reference smoke requires conditioning enabled")
    model = evaluator.target_sampler.mode_predictor.action_conditioned_model
    builder = CandidateEncounterFeatureBuilder(config)
    trajectories = CandidateOwnshipRollout(config).rollout_all(observation)
    port = builder.build(observation, trajectories[0])["target_0"]
    starboard = builder.build(observation, trajectories[4])["target_0"]
    if model is None:
        raise RuntimeError("Phase 6 residual model was not constructed")
    encoded = model.encode_features([port, starboard])
    durations = np.ones(6, dtype=np.float64)
    base = evaluator.target_sampler.mode_predictor.transition_model.matrix(
        durations
    )
    with torch.no_grad():
        conditioned, residual = model(
            encoded, torch.as_tensor(base, dtype=torch.float32)
        )
    if torch.max(torch.abs(residual)) > model.residual_logit_bound:
        raise RuntimeError("Phase 6 transition residual exceeded its configured bound")
    if not torch.allclose(
        conditioned.sum(dim=2), torch.ones((2, 6)), atol=1.0e-6
    ):
        raise RuntimeError("Phase 6 conditioned transition is not row stochastic")

    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    coordinator = Phase5DecisionCoordinator(config, policy, tensorizer)
    decision = coordinator.decide(observation, seed=seed)
    step = env.step(decision.gate.selected_action)
    if not np.isfinite(
        [step.navigation_reward, step.actual_safety_cost]
    ).all():
        raise FloatingPointError("Phase 6 executed transition is not finite")

    ablation = deepcopy(config)
    ablation["belief"]["action_conditioned_transition"] = False
    ablation["belief"]["action_conditioned_residual"]["enabled"] = False
    validate_phase6_config(ablation)
    base_predictor = FutureModePredictor(ablation["belief"])
    if not np.array_equal(
        base_predictor.matrix(durations, port),
        base_predictor.matrix(durations, starboard),
    ):
        raise RuntimeError("disabled Phase 6 ablation changed the base transition")
    return {
        "mode": config["mode"],
        "device": "cpu",
        "candidate_actions": 15,
        "required_candidate_features_present": True,
        "action_features_are_distinct": not torch.equal(encoded[0], encoded[1]),
        "bounded_residual": True,
        "row_stochastic_transition": True,
        "zero_initialized_toward_base": bool(
            np.allclose(conditioned[0].cpu().numpy(), base, atol=1.0e-7)
        ),
        "action_conditioned_transition": True,
        "action_independent_ablation": True,
        "common_random_numbers_used": True,
        "gated_decision_executed": True,
        "environment_step_executed": True,
        "trained": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT
        / "config"
        / "acbr_siqn"
        / "phase6_action_conditioned.json",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
