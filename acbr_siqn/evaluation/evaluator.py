"""Deterministic Phase 7 episode and scenario-suite evaluation."""

from __future__ import annotations

from time import perf_counter
from typing import Sequence

import numpy as np
import torch

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
)
from acbr_siqn.belief.mode_definitions import ALL_MODES, MODE_INDEX
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.evaluation.calibration import (
    belief_calibration,
    switch_detection_metrics,
)
from acbr_siqn.evaluation.metrics import (
    EpisodeMetrics,
    EvaluationReport,
    trajectory_errors,
)
from acbr_siqn.evaluation.oracle import OracleSnapshotProvider, apply_oracle_beliefs
from acbr_siqn.evaluation.scenario_suite import (
    CanonicalScenarioSuite,
    ScenarioDefinition,
)
from acbr_siqn.policy.decision_gate import Phase5DecisionCoordinator
from acbr_siqn.policy.model import Phase2Policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer


class ScenarioEvaluator:
    """Run completed configured episodes without exposing oracle data to policy."""

    def __init__(
        self,
        config: dict,
        policy: Phase2Policy,
        tensorizer: SceneTensorizer,
        checkpoint_id: str,
        action_conditioned_model: ActionConditionedTransitionResidual | None = None,
        device: str | torch.device = "cpu",
    ):
        if not checkpoint_id:
            raise ValueError("ScenarioEvaluator requires a checkpoint identifier")
        self.config = config
        self.policy = policy
        self.tensorizer = tensorizer
        self.checkpoint_id = checkpoint_id
        self.action_conditioned_model = action_conditioned_model
        self.device = torch.device(device)
        self.suite = CanonicalScenarioSuite(config)
        self.calibration_bins = int(config["evaluation"]["calibration_bins"])
        self.switch_threshold = float(
            config["evaluation"]["switch_probability_threshold"]
        )
        self.switch_window = int(config["evaluation"]["switch_detection_window"])

    def run_episode(
        self,
        definition: ScenarioDefinition,
        seed: int,
        oracle: bool = False,
    ) -> EpisodeMetrics:
        """Run one scenario until its environment terminates or truncates."""

        scenario_config = self.suite.build_config(definition, seed, oracle=oracle)
        environment = ACBREnv(
            scenario_config,
            seed=int(scenario_config["training"]["seed"]),
        )
        observation, _ = environment.reset(
            seed=int(scenario_config["training"]["seed"])
        )
        coordinator = Phase5DecisionCoordinator(
            scenario_config,
            self.policy,
            self.tensorizer,
            device=self.device,
            action_conditioned_model=self.action_conditioned_model,
        )
        oracle_provider = OracleSnapshotProvider(environment) if oracle else None
        navigation_return = 0.0
        domain_steps = 0
        cpa_steps = 0
        collision = False
        success = False
        path_length = 0.0
        previous_position = np.asarray(observation.ownship[:2], dtype=np.float64)
        colregs_scores: list[float] = []
        decision_times: list[float] = []
        risk_percentiles: list[float] = []
        belief_probabilities: list[np.ndarray] = []
        belief_labels: list[int] = []
        switch_probabilities: dict[str, list[float]] = {}
        true_switch_steps: dict[str, list[int]] = {}
        predicted_next_positions: list[np.ndarray] = []
        true_next_positions: list[np.ndarray] = []

        while True:
            decision_observation = observation
            if oracle_provider is not None:
                oracle_states = oracle_provider.snapshot()
                snapshot = {item.target_id: item for item in oracle_states}
                for belief in observation.belief_summaries:
                    truth = snapshot[belief.target_id]
                    belief_probabilities.append(
                        np.asarray(
                            [belief.mode_probabilities[mode] for mode in ALL_MODES],
                            dtype=np.float64,
                        )
                    )
                    belief_labels.append(MODE_INDEX[truth.maneuver_mode])
                    switch_probabilities.setdefault(belief.target_id, []).append(
                        float(belief.switch_probability)
                    )
                    if truth.switch_occurred:
                        true_switch_steps.setdefault(belief.target_id, []).append(
                            environment.episode_step
                        )
                decision_observation = apply_oracle_beliefs(
                    observation, oracle_states
                )

            prediction_by_target = {
                belief.target_id: np.asarray(belief.state_mean[:2])
                + np.asarray(belief.state_mean[2:4])
                * float(scenario_config["prediction"]["time_step_seconds"])
                for belief in observation.belief_summaries
            }
            start = perf_counter()
            decision = coordinator.decide(
                decision_observation,
                seed=int(scenario_config["training"]["seed"])
                + environment.episode_step,
            )
            decision_times.append((perf_counter() - start) * 1000.0)
            action = decision.gate.selected_action
            candidate_cvars = np.asarray(
                [item.upper_tail_cvar for item in decision.short_term_risk]
            )
            selected_cvar = candidate_cvars[action]
            risk_percentiles.append(
                float(np.mean(candidate_cvars < selected_cvar))
            )
            colregs_scores.append(float(decision.colregs_scores[action]))
            result = environment.step(action, emergency_redecision=decision.emergency)
            navigation_return += float(result.navigation_reward)
            domain_steps += int(result.info.safety.ship_domain_intrusion > 0.0)
            cpa_steps += int(result.info.safety.dangerous_cpa > 0.0)
            collision = collision or result.info.safety.collision > 0.0
            current_position = np.asarray(result.observation.ownship[:2], dtype=np.float64)
            path_length += float(np.linalg.norm(current_position - previous_position))
            previous_position = current_position
            actual_by_target = {
                history.target_id: np.asarray(history.states[-1][:2], dtype=np.float64)
                for history in result.observation.target_history
                if history.states
            }
            for target_id, predicted in prediction_by_target.items():
                if target_id in actual_by_target:
                    predicted_next_positions.append(predicted)
                    true_next_positions.append(actual_by_target[target_id])
            observation = result.observation
            if result.terminated or result.truncated:
                success = result.info.termination_reason == "goal"
                break

        belief_brier = None
        belief_ece = None
        if belief_probabilities:
            calibration = belief_calibration(
                np.stack(belief_probabilities),
                belief_labels,
                self.calibration_bins,
            )
            belief_brier = calibration.brier_score
            belief_ece = calibration.expected_calibration_error
        switch_recall = None
        switch_delay = None
        if oracle_provider is not None and switch_probabilities:
            switch_metrics = [
                switch_detection_metrics(
                    true_switch_steps.get(target_id, []),
                    probabilities,
                    self.switch_threshold,
                    self.switch_window,
                )
                for target_id, probabilities in switch_probabilities.items()
            ]
            switch_recall = float(np.mean([item.recall for item in switch_metrics]))
            switch_delay = float(
                np.mean([item.mean_detection_delay for item in switch_metrics])
            )
        trajectory_ade = None
        trajectory_fde = None
        if predicted_next_positions:
            predicted = np.asarray(predicted_next_positions)[:, None, :]
            truth = np.asarray(true_next_positions)[:, None, :]
            trajectory_ade, trajectory_fde = trajectory_errors(predicted, truth)
        return EpisodeMetrics(
            scenario_id=definition.scenario_id,
            behavior_partition=definition.partition,
            seed=int(scenario_config["training"]["seed"]),
            oracle=bool(oracle),
            collision=float(collision),
            domain_intrusion_steps=float(domain_steps),
            dangerous_cpa_steps=float(cpa_steps),
            success=float(success),
            navigation_return=float(navigation_return),
            path_length=float(path_length),
            episode_steps=float(environment.episode_step),
            mean_colregs_violation_score=float(np.mean(colregs_scores)),
            mean_decision_time_ms=float(np.mean(decision_times)),
            p95_decision_time_ms=float(np.percentile(decision_times, 95.0)),
            selected_risk_percentile=float(np.mean(risk_percentiles)),
            belief_brier_score=belief_brier,
            belief_ece=belief_ece,
            switch_detection_recall=switch_recall,
            switch_detection_delay_steps=switch_delay,
            trajectory_ade=trajectory_ade,
            trajectory_fde=trajectory_fde,
        )

    def evaluate(
        self,
        definitions: Sequence[ScenarioDefinition],
        seeds: Sequence[int],
        oracle: bool = False,
    ) -> EvaluationReport:
        """Run an explicit deterministic scenario/seed Cartesian product."""

        episodes = [
            self.run_episode(definition, int(seed), oracle=oracle)
            for definition in definitions
            for seed in seeds
        ]
        return EvaluationReport.from_episodes(
            episodes,
            checkpoint_id=self.checkpoint_id,
            resolved_config=self.config,
            oracle=oracle,
        )
