"""Phase 7 curriculum collection, replay update, and checkpoint orchestration."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from acbr_siqn.belief.action_conditioned_transition import (
    ActionConditionedTransitionResidual,
)
from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.policy.decision_gate import Phase5DecisionCoordinator
from acbr_siqn.policy.model import Phase2Policy, build_phase2_policy
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.training.checkpointing import (
    checkpoint_identifier,
    load_checkpoint,
    save_checkpoint,
)
from acbr_siqn.training.curriculum import CurriculumSchedule
from acbr_siqn.training.replay_buffer import ReplayBuffer, Transition
from acbr_siqn.training.trainer import Phase2Losses, Phase2Trainer
from acbr_siqn.utils.seeding import seed_everything


PHASE7_TRAINING_STATE_VERSION = 2


@dataclass(frozen=True)
class Phase7TrainingSmokeResult:
    """Actual counts/losses from a bounded CPU training integration run."""

    environment_steps: int
    replay_size: int
    update_count: int
    task_loss: float
    safety_loss: float
    active_curriculum_stage: str


class Phase7TrainingRunner:
    """Collect through the safety/COLREGs gate and update separated learners."""

    def __init__(
        self,
        config: dict[str, Any],
        policy: Phase2Policy | None = None,
        device: str = "cpu",
    ):
        self.config = config
        self.device = device
        seed_everything(int(config["training"]["seed"]))
        self.tensorizer = SceneTensorizer(config["observation"])
        self.policy = (
            build_phase2_policy(config, self.tensorizer)
            if policy is None
            else policy
        )
        self.trainer = Phase2Trainer(
            config, self.policy, self.tensorizer, device=device
        )
        training = config["training"]
        self.replay = ReplayBuffer(
            capacity=int(training["replay_capacity"]),
            batch_size=int(training["batch_size"]),
            seed=int(training["seed"]),
        )
        self.curriculum = CurriculumSchedule(training["curriculum"])
        residual_config = config["belief"]["action_conditioned_residual"]
        self.action_conditioned_model = ActionConditionedTransitionResidual(
            residual_config
        )
        self.rng = np.random.default_rng(int(training["seed"]))
        self.environment_steps = 0
        self._stage_name = ""
        self.environment: ACBREnv | None = None
        self.coordinator: Phase5DecisionCoordinator | None = None
        self.observation = None
        self.decision_evidence: list[dict[str, Any]] = []
        self._reset_for_current_stage()

    def _reset_for_current_stage(self) -> None:
        episode_seed = int(self.config["training"]["seed"]) + self.environment_steps
        stage_config = self.curriculum.apply(
            self.config,
            self.environment_steps,
            episode_seed,
        )
        self._stage_name = str(stage_config["training"]["active_curriculum_stage"])
        self.environment = ACBREnv(
            stage_config, seed=int(stage_config["training"]["seed"])
        )
        self.observation, _ = self.environment.reset(
            seed=int(stage_config["training"]["seed"])
        )
        self.coordinator = Phase5DecisionCoordinator(
            stage_config,
            self.trainer.policy,
            self.tensorizer,
            device=self.device,
            action_conditioned_model=self.action_conditioned_model,
        )

    def _collection_action(self, decision, epsilon: float) -> int:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("collection epsilon must lie in [0, 1]")
        if self.rng.random() >= epsilon:
            return int(decision.gate.selected_action)
        candidates = (
            decision.gate.rule_eligible_actions
            or decision.gate.safe_actions
            or (decision.gate.selected_action,)
        )
        return int(candidates[int(self.rng.integers(len(candidates)))])

    def collect_steps(
        self,
        count: int,
        epsilon: float,
        progress_callback: Callable[[int], None] | None = None,
    ) -> int:
        """Collect actual environment costs without bypassing the safety gate."""

        if count <= 0:
            raise ValueError("collection count must be positive")
        collected = 0
        while collected < count:
            if self.environment is None or self.coordinator is None:
                raise RuntimeError("Phase 7 collection environment is unavailable")
            stage = self.curriculum.stage_for_step(self.environment_steps)
            if stage.name != self._stage_name:
                self._reset_for_current_stage()
            decision = self.coordinator.decide(
                self.observation,
                seed=int(self.config["training"]["seed"])
                + self.environment_steps,
                current_longitudinal_command=(
                    self.environment.command_controller.applied_longitudinal_command
                ),
                current_yaw_rate_command=(
                    self.environment.command_controller.applied_yaw_rate_command
                ),
            )
            action = self._collection_action(decision, epsilon)
            result = self.environment.step(
                action, emergency_redecision=decision.emergency
            )
            risk = decision.short_term_risk[action]
            self.decision_evidence.append(
                {
                    "environment_step": self.environment_steps,
                    "task_q_values": list(decision.task_q_values),
                    "short_term_cvar": [item.upper_tail_cvar for item in decision.short_term_risk],
                    "predicted_collision_probability": [item.predicted_collision_probability for item in decision.short_term_risk],
                    "long_term_cvar": list(decision.long_term_cvar),
                    "short_safe_mask": [index in decision.gate.short_term_safe_actions for index in range(15)],
                    "long_safe_mask": [index in decision.gate.long_term_safe_actions for index in range(15)],
                    "final_safe_mask": [index in decision.gate.safe_actions for index in range(15)],
                    "colregs_scores": list(decision.colregs_scores),
                    "selected_action": int(decision.gate.selected_action),
                    "empty_safe_fallback": decision.gate.used_empty_safe_set_fallback,
                    "emergency": decision.emergency,
                }
            )
            behavior_families = sorted(
                {family for _, family in result.info.target_behaviors}
            )
            self.replay.add(
                Transition(
                    observation=self.observation,
                    action=action,
                    navigation_reward=result.navigation_reward,
                    actual_safety_cost=result.actual_safety_cost,
                    next_observation=result.observation,
                    terminated=result.terminated,
                    truncated=result.truncated,
                    requested_action=result.info.action.requested_index,
                    resolved_action=result.info.action.selected_index,
                    executed_command=(
                        result.info.action.applied_longitudinal_command,
                        result.info.action.applied_yaw_rate_command,
                    ),
                    safety_components=(
                        result.info.safety.collision,
                        result.info.safety.ship_domain_intrusion,
                        result.info.safety.dangerous_cpa,
                    ),
                    belief_summary=self.observation.belief_summaries,
                    encounter_phase=",".join(
                        sorted({context.phase.value for context in decision.rule_contexts})
                    ),
                    short_term_cvar=risk.upper_tail_cvar,
                    predicted_collision_probability=risk.predicted_collision_probability,
                    colregs_score=decision.colregs_scores[action],
                    scenario_id=f"curriculum:{self._stage_name}",
                    behavior_family="+".join(behavior_families),
                )
            )
            self.environment_steps += 1
            collected += 1
            if progress_callback is not None:
                progress_callback(self.environment_steps)
            if result.terminated or result.truncated:
                self._reset_for_current_stage()
            else:
                self.observation = result.observation
        return collected

    def train_updates(self, count: int) -> Phase2Losses:
        """Run bounded replay updates after checking one full batch exists."""

        if count <= 0:
            raise ValueError("update count must be positive")
        if len(self.replay) < self.replay.batch_size:
            raise ValueError("Phase 7 replay does not contain one training batch")
        losses: Phase2Losses | None = None
        for _ in range(count):
            losses = self.trainer.update_from_replay(self.replay)
        if losses is None or not np.isfinite(
            [losses.task_loss, losses.safety_loss]
        ).all():
            raise FloatingPointError("Phase 7 training losses are invalid")
        return losses

    def smoke(self) -> Phase7TrainingSmokeResult:
        """Collect one configured batch and execute configured smoke updates."""

        training = self.config["training"]
        self.collect_steps(
            int(training["smoke_collection_steps"]),
            float(training["exploration_epsilon"]),
        )
        update_count = int(training["smoke_updates"])
        losses = self.train_updates(update_count)
        return Phase7TrainingSmokeResult(
            environment_steps=self.environment_steps,
            replay_size=len(self.replay),
            update_count=update_count,
            task_loss=losses.task_loss,
            safety_loss=losses.safety_loss,
            active_curriculum_stage=self._stage_name,
        )

    def save(self, path: str | Path) -> str:
        """Save exact model, replay, RNG, and in-progress episode state."""

        if self.environment is None or self.coordinator is None:
            raise RuntimeError("Phase 7 training environment is unavailable")
        training_state = {
            "version": PHASE7_TRAINING_STATE_VERSION,
            "resume_at_episode_boundary": self.environment.episode_step == 0,
            "environment_state": copy.deepcopy(self.environment),
            "observation": copy.deepcopy(self.observation),
            "encounter_phase_state": self.coordinator.phase_machine.state_dict(),
            "environment_steps": self.environment_steps,
            "active_curriculum_stage": self._stage_name,
            "replay": self.replay.state_dict(),
            "runner_rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "trainer_rng_state": copy.deepcopy(
                self.trainer.rng.bit_generator.state
            ),
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state_all": (
                torch.cuda.get_rng_state_all()
                if str(self.device).startswith("cuda") and torch.cuda.is_available()
                else None
            ),
        }

        save_checkpoint(
            path,
            self.trainer.policy,
            self.trainer.target_policy,
            self.trainer.optimizer,
            resolved_config=self.config,
            random_seed=int(self.config["training"]["seed"]),
            training_step=self.trainer.training_step,
            normalization_statistics={"type": "identity"},
            auxiliary_models={
                "action_conditioned_transition": self.action_conditioned_model
            },
            auxiliary_optimizers={
                "task_optimizer": self.trainer.task_optimizer,
                "safety_optimizer": self.trainer.safety_optimizer,
            },
            training_state=training_state,
        )
        return checkpoint_identifier(path)

    def load(self, path: str | Path) -> dict[str, Any]:
        """Resume model, replay, curriculum position, and all training RNGs."""

        metadata = load_checkpoint(
            path,
            self.trainer.policy,
            self.trainer.target_policy,
            self.trainer.optimizer,
            map_location=self.device,
            auxiliary_models={
                "action_conditioned_transition": self.action_conditioned_model
            },
            auxiliary_optimizers={
                "task_optimizer": self.trainer.task_optimizer,
                "safety_optimizer": self.trainer.safety_optimizer,
            },
        )
        saved_config = metadata["resolved_config"]
        compatible_budget_extension = False
        if isinstance(saved_config, dict):
            saved_steps = int(saved_config["training"]["experiment"]["total_environment_steps"])
            current_steps = int(self.config["training"]["experiment"]["total_environment_steps"])
            saved_copy = copy.deepcopy(saved_config)
            current_copy = copy.deepcopy(self.config)
            saved_copy["training"]["experiment"]["total_environment_steps"] = current_steps
            current_copy["training"]["experiment"]["total_environment_steps"] = current_steps
            compatible_budget_extension = current_steps >= saved_steps and saved_copy == current_copy
        if saved_config != self.config and not compatible_budget_extension:
            raise ValueError(
                "Phase 7 resume requires the exact resolved checkpoint config"
            )
        training_state = metadata.get("training_state", {})
        if training_state.get("version") != PHASE7_TRAINING_STATE_VERSION:
            raise ValueError("checkpoint has no compatible Phase 7 training state")
        self.environment_steps = int(training_state["environment_steps"])
        self.replay = ReplayBuffer.from_state_dict(training_state["replay"])
        self.trainer.training_step = int(metadata["training_step"])
        self.rng.bit_generator.state = copy.deepcopy(
            training_state["runner_rng_state"]
        )
        self.trainer.rng.bit_generator.state = copy.deepcopy(
            training_state["trainer_rng_state"]
        )
        environment = training_state.get("environment_state")
        if not isinstance(environment, ACBREnv):
            raise ValueError("checkpoint has no compatible environment state")
        self.environment = copy.deepcopy(environment)
        self.observation = copy.deepcopy(training_state["observation"])
        self._stage_name = str(training_state["active_curriculum_stage"])
        self.coordinator = Phase5DecisionCoordinator(
            self.environment.config,
            self.trainer.policy,
            self.tensorizer,
            device=self.device,
            action_conditioned_model=self.action_conditioned_model,
        )
        self.coordinator.phase_machine.load_state_dict(
            training_state["encounter_phase_state"]
        )
        random.setstate(training_state["python_random_state"])
        np.random.set_state(training_state["numpy_random_state"])
        torch.set_rng_state(training_state["torch_rng_state"].cpu())
        cuda_rng_states = training_state.get("torch_cuda_rng_state_all")
        if cuda_rng_states is not None:
            if not torch.cuda.is_available():
                raise ValueError(
                    "checkpoint contains CUDA RNG state but CUDA is unavailable"
                )
            torch.cuda.set_rng_state_all(cuda_rng_states)
        expected_stage = self.curriculum.stage_for_step(self.environment_steps).name
        if self._stage_name != expected_stage:
            raise ValueError("checkpoint curriculum stage does not match its step")
        return metadata
