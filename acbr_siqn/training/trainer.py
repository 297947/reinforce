"""Minimal Phase 2 Double-DQN and safety-IQN CPU update implementation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acbr_siqn.environment.contracts import SceneObservation
from acbr_siqn.policy.model import Phase2Policy
from acbr_siqn.policy.safety_iqn import gather_action_quantiles, quantile_huber_loss
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.policy.task_dueling_dqn import double_dqn_next_values
from acbr_siqn.training.replay_buffer import Transition


@dataclass(frozen=True)
class Phase2Losses:
    """Scalar losses from one task and one safety update."""

    task_loss: float
    safety_loss: float


class Phase2Trainer:
    """Train task Q from navigation reward and safety IQN from actual cost only."""

    def __init__(
        self,
        config: dict[str, Any],
        policy: Phase2Policy,
        tensorizer: SceneTensorizer,
        device: str | torch.device = "cpu",
    ):
        self.config = config
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.target_policy = copy.deepcopy(policy).to(self.device)
        self.target_policy.eval()
        for parameter in self.target_policy.parameters():
            parameter.requires_grad_(False)
        self.tensorizer = tensorizer
        training = config["training"]
        self.task_gamma = float(training["task_gamma"])
        self.safety_gamma = float(training["safety_gamma"])
        self.target_tau = float(training["target_update_tau"])
        self.bootstrap_on_truncation = bool(training["bootstrap_on_truncation"])
        self.gradient_clip_norm = float(training["gradient_clip_norm"])
        self.quantile_kappa = float(config["safety_iqn"]["quantile_huber_kappa"])
        self.num_tau = int(config["safety_iqn"]["default_num_tau"])
        self.num_target_tau = int(config["safety_iqn"]["target_num_tau"])
        # Keep separate optimizers so Smoke B/C can prove one learner is
        # updated while the other learner is frozen. ``optimizer`` remains a
        # compatibility alias for legacy callers and checkpoint tests.
        self.task_optimizer = torch.optim.Adam(
            list(self.policy.shared_encoder.parameters())
            + list(self.policy.task_head.parameters()),
            lr=float(training["learning_rate"]),
        )
        self.safety_optimizer = torch.optim.Adam(
            list(self.policy.shared_encoder.parameters())
            + list(self.policy.safety_head.parameters()),
            lr=float(training["learning_rate"]),
        )
        self.optimizer = self.task_optimizer
        self.rng = np.random.default_rng(int(training["seed"]))
        self.training_step = 0

    def select_action(self, observation: SceneObservation, epsilon: float = 0.0) -> int:
        """Select an epsilon-greedy action from scalar task Q-values."""

        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must lie in [0, 1]")
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.config["task_network"]["action_count"]))
        was_training = self.policy.training
        self.policy.eval()
        with torch.no_grad():
            inputs = self.tensorizer.batch([observation], self.device)
            action = int(self.policy.task_values(inputs).argmax(dim=1).item())
        self.policy.train(was_training)
        return action

    @staticmethod
    def immediate_safety_costs(
        transitions: Sequence[Transition], device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        """Extract only environment actual costs, never short-horizon predictions."""

        return torch.tensor(
            [transition.actual_safety_cost for transition in transitions],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(-1)

    def _bootstrap_mask(self, transitions: Sequence[Transition]) -> torch.Tensor:
        if self.bootstrap_on_truncation:
            done = [transition.terminated for transition in transitions]
        else:
            done = [
                transition.terminated or transition.truncated
                for transition in transitions
            ]
        return 1.0 - torch.tensor(
            done, dtype=torch.float32, device=self.device
        ).unsqueeze(-1)

    def _actions(self, transitions: Sequence[Transition]) -> torch.Tensor:
        return torch.tensor(
            [transition.action for transition in transitions],
            dtype=torch.long,
            device=self.device,
        )

    def update_task(self, transitions: Sequence[Transition]) -> float:
        """Run one scalar navigation Dueling Double-DQN update."""

        observations = self.tensorizer.batch(
            [transition.observation for transition in transitions], self.device
        )
        next_observations = self.tensorizer.batch(
            [transition.next_observation for transition in transitions], self.device
        )
        actions = self._actions(transitions)
        rewards = torch.tensor(
            [transition.navigation_reward for transition in transitions],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(-1)
        bootstrap = self._bootstrap_mask(transitions)

        self.task_optimizer.zero_grad(set_to_none=True)
        q_values = self.policy.task_values(observations)
        selected_q = q_values.gather(1, actions.unsqueeze(-1))
        with torch.no_grad():
            online_next = self.policy.task_values(next_observations)
            target_next = self.target_policy.task_values(next_observations)
            next_values = double_dqn_next_values(online_next, target_next)
            targets = rewards + self.task_gamma * bootstrap * next_values
        loss = F.smooth_l1_loss(selected_q, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("task loss is NaN or infinite")
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.gradient_clip_norm)
        self.task_optimizer.step()
        self.training_step += 1
        return float(loss.detach().cpu())

    def update_safety(self, transitions: Sequence[Transition]) -> float:
        """Run one distributional update using actual one-step safety costs."""

        observations = self.tensorizer.batch(
            [transition.observation for transition in transitions], self.device
        )
        next_observations = self.tensorizer.batch(
            [transition.next_observation for transition in transitions], self.device
        )
        actions = self._actions(transitions)
        costs = self.immediate_safety_costs(transitions, self.device)
        bootstrap = self._bootstrap_mask(transitions)

        self.safety_optimizer.zero_grad(set_to_none=True)
        quantiles, taus = self.policy.safety_quantiles(
            observations, num_tau=self.num_tau
        )
        selected_quantiles = gather_action_quantiles(quantiles, actions)
        with torch.no_grad():
            next_task_values = self.policy.task_values(next_observations)
            next_actions = next_task_values.argmax(dim=1)
            next_quantiles, _ = self.target_policy.safety_quantiles(
                next_observations, num_tau=self.num_target_tau
            )
            selected_next_quantiles = gather_action_quantiles(
                next_quantiles, next_actions
            )
            target_quantiles = costs.unsqueeze(1) + (
                self.safety_gamma
                * bootstrap.unsqueeze(1)
                * selected_next_quantiles
            )
        loss = quantile_huber_loss(
            selected_quantiles,
            target_quantiles,
            taus,
            kappa=self.quantile_kappa,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.gradient_clip_norm)
        self.safety_optimizer.step()
        self.training_step += 1
        return float(loss.detach().cpu())

    def soft_update_target(self) -> None:
        """Polyak-update all shared and head parameters."""

        with torch.no_grad():
            for target_parameter, online_parameter in zip(
                self.target_policy.parameters(), self.policy.parameters()
            ):
                target_parameter.mul_(1.0 - self.target_tau)
                target_parameter.add_(online_parameter, alpha=self.target_tau)

    def update_from_replay(self, replay) -> Phase2Losses:
        """Sample once, run one task and one safety update, then update targets."""

        transitions = replay.sample()
        task_loss = self.update_task(transitions)
        safety_loss = self.update_safety(transitions)
        self.soft_update_target()
        return Phase2Losses(task_loss=task_loss, safety_loss=safety_loss)

    def update_task_from_replay(self, replay) -> float:
        """Run only the navigation Task-DQN update on one replay batch."""

        return self.update_task(replay.sample())

    def update_safety_from_replay(self, replay) -> float:
        """Run only the actual-cost Safety-IQN update on one replay batch."""

        return self.update_safety(replay.sample())
