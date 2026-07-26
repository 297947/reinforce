"""Risk-distorted behavior with complete-distribution Double-IQN training."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from tmi_iqn.model import DQNPolicy, ReturnIQN, quantile_huber_loss, sample_training_taus
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.replay import ReplayBatch, ReplayBuffer


@dataclass(frozen=True)
class UpdateMetrics:
    loss: float
    mean_abs_td_error: float
    gradient_norm: float
    training_tau_min: float
    training_tau_max: float
    target_tau_min: float
    target_tau_max: float


def _target_set_parameters(
    config: dict[str, Any], state_dimension: int
) -> tuple[tuple[int, int, int] | None, int | None]:
    """Resolve the opt-in target-set layout while preserving legacy models."""

    encoder = str(config.get("scene_encoder", "flat"))
    if encoder == "flat":
        return None, None
    if encoder != "target_deep_sets":
        raise ValueError(f"unsupported scene_encoder {encoder!r}")
    target_count = int(config["max_targets"])
    target_dimension = int(SceneVectorizer.TARGET_FEATURES)
    target_start = int(state_dimension) - target_count * target_dimension
    if target_start != (
        SceneVectorizer.FIXED_FEATURES
        + int(config["max_static_obstacles"]) * SceneVectorizer.STATIC_FEATURES
    ):
        raise ValueError("state dimension is incompatible with target Deep Sets")
    return (
        (target_start, target_count, target_dimension),
        int(config["target_set_hidden_dimension"]),
    )


def risk_sensitive_next_actions(
    model: ReturnIQN,
    next_states: torch.Tensor,
    next_alpha: torch.Tensor,
    num_quantiles: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select Double-IQN next actions using each replayed ``next_alpha``."""

    values, taus = model.action_values(next_states, next_alpha, num_quantiles)
    return values.argmax(dim=1), taus


class TMIQNAgent:
    """Online/target return IQNs with distinct action and training quantiles."""

    def __init__(self, config: dict[str, Any], state_dimension: int, action_count: int):
        self.config = config
        self.device = torch.device("cpu")
        self.num_training_quantiles = int(config["num_quantiles_train"])
        self.num_action_quantiles = int(config["num_quantiles_action"])
        self.gamma = float(config["gamma"])
        self.kappa = float(config["quantile_huber_kappa"])
        self.gradient_clip = float(config["gradient_clip_norm"])
        self.bootstrap_on_truncation = bool(config["bootstrap_on_truncation"])
        target_layout, target_hidden = _target_set_parameters(
            config, state_dimension
        )
        self.online = ReturnIQN(
            state_dimension,
            action_count,
            int(config["hidden_dimension"]),
            int(config["cosine_embedding_dimension"]),
            self.num_action_quantiles,
            target_set_layout=target_layout,
            target_hidden_dimension=target_hidden,
        ).to(self.device)
        self.target = copy.deepcopy(self.online).to(self.device).eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=float(config["learning_rate"])
        )
        self.rng = np.random.default_rng(int(config["seed"]) + 13)
        self.torch_generator = torch.Generator(device="cpu")
        self.torch_generator.manual_seed(int(config["seed"]) + 29)
        self.update_step = 0
        self.last_action_values: np.ndarray | None = None

    def select_action(
        self, state: np.ndarray, alpha: float, epsilon: float = 0.0
    ) -> tuple[int, np.ndarray]:
        """Risk-sensitive epsilon-greedy action selection under inference mode."""

        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must lie in [0,1]")
        # A deterministic evaluation must not perturb the exploration RNG used
        # by subsequent training collection.
        if epsilon > 0.0 and self.rng.random() < epsilon:
            action = int(self.rng.integers(self.online.action_count))
            values = np.full(self.online.action_count, np.nan, dtype=np.float32)
            self.last_action_values = values
            return action, values
        was_training = self.online.training
        self.online.eval()
        with torch.inference_mode():
            states = torch.from_numpy(np.asarray(state, dtype=np.float32)).reshape(1, -1)
            alphas = torch.tensor([alpha], dtype=torch.float32)
            values, _ = self.online.action_values(
                states, alphas, self.num_action_quantiles
            )
            values_array = values[0].numpy().copy()
            action = int(values.argmax(dim=1)[0])
        self.online.train(was_training)
        self.last_action_values = values_array
        return action, values_array

    def diagnostic_action_values(
        self, state: np.ndarray, alpha: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return full-mean and lower-tail values without touching any RNG state."""

        was_training = self.online.training
        self.online.eval()
        with torch.inference_mode():
            states = torch.from_numpy(np.asarray(state, dtype=np.float32)).reshape(1, -1)
            lower_alpha = torch.tensor([alpha], dtype=torch.float32)
            full_alpha = torch.ones(1, dtype=torch.float32)
            lower, _ = self.online.action_values(
                states, lower_alpha, self.num_action_quantiles
            )
            full, _ = self.online.action_values(
                states, full_alpha, self.num_action_quantiles
            )
        self.online.train(was_training)
        return full[0].numpy().copy(), lower[0].numpy().copy()

    @staticmethod
    def _tensor(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(array)).to(dtype=dtype)

    def update(self, replay: ReplayBuffer) -> UpdateMetrics:
        """Run one full-distribution quantile regression update."""

        batch = replay.sample(int(self.config["batch_size"]))
        states = self._tensor(batch.states, torch.float32)
        actions = self._tensor(batch.actions, torch.long)
        rewards = self._tensor(batch.rewards, torch.float32).reshape(-1, 1, 1)
        next_states = self._tensor(batch.next_states, torch.float32)
        next_alpha = self._tensor(batch.next_alphas, torch.float32)
        dones = self._tensor(batch.dones, torch.float32).reshape(-1, 1, 1)
        batch_size = states.shape[0]

        online_taus = sample_training_taus(
            batch_size,
            self.num_training_quantiles,
            generator=self.torch_generator,
        )
        predicted_all = self.online(states, online_taus)
        predicted = predicted_all.gather(
            2,
            actions.reshape(-1, 1, 1).expand(-1, self.num_training_quantiles, 1),
        )
        with torch.no_grad():
            next_actions, _ = risk_sensitive_next_actions(
                self.online,
                next_states,
                next_alpha,
                self.num_action_quantiles,
            )
            target_taus = sample_training_taus(
                batch_size,
                self.num_training_quantiles,
                generator=self.torch_generator,
            )
            target_all = self.target(next_states, target_taus)
            target_next = target_all.gather(
                2,
                next_actions.reshape(-1, 1, 1).expand(
                    -1, self.num_training_quantiles, 1
                ),
            )
            target = rewards + self.gamma * (1.0 - dones) * target_next

        self.optimizer.zero_grad(set_to_none=True)
        loss, mean_absolute_td = quantile_huber_loss(
            predicted, target, online_taus, self.kappa
        )
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            self.online.parameters(), self.gradient_clip
        )
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("gradient norm is NaN or infinite")
        self.optimizer.step()
        self.update_step += 1
        return UpdateMetrics(
            loss=float(loss.detach()),
            mean_abs_td_error=float(mean_absolute_td),
            gradient_norm=float(gradient_norm),
            training_tau_min=float(online_taus.min()),
            training_tau_max=float(online_taus.max()),
            target_tau_min=float(target_taus.min()),
            target_tau_max=float(target_taus.max()),
        )

    def hard_update_target(self) -> None:
        """Copy online parameters into the target network."""

        self.target.load_state_dict(self.online.state_dict())

    def state_dict(self) -> dict[str, Any]:
        """Return model, optimizer and local RNG states."""

        return {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_step": self.update_step,
            "numpy_rng": copy.deepcopy(self.rng.bit_generator.state),
            "torch_generator": self.torch_generator.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore model, optimizer and local RNG states."""

        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.update_step = int(state["update_step"])
        self.rng.bit_generator.state = copy.deepcopy(state["numpy_rng"])
        self.torch_generator.set_state(state["torch_generator"])


class DQNAgent:
    """Risk-neutral scalar Double-DQN behind the same experiment interface."""

    def __init__(self, config: dict[str, Any], state_dimension: int, action_count: int):
        self.config = config
        target_layout, target_hidden = _target_set_parameters(
            config, state_dimension
        )
        self.online = DQNPolicy(
            state_dimension,
            action_count,
            int(config["hidden_dimension"]),
            target_set_layout=target_layout,
            target_hidden_dimension=target_hidden,
        )
        self.target = copy.deepcopy(self.online).eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=float(config["learning_rate"])
        )
        self.gradient_clip = float(config["gradient_clip_norm"])
        self.gamma = float(config["gamma"])
        self.rng = np.random.default_rng(int(config["seed"]) + 13)
        self.torch_generator = torch.Generator(device="cpu")
        self.torch_generator.manual_seed(int(config["seed"]) + 29)
        self.update_step = 0
        self.last_action_values: np.ndarray | None = None

    def select_action(
        self, state: np.ndarray, alpha: float, epsilon: float = 0.0
    ) -> tuple[int, np.ndarray]:
        if epsilon > 0.0 and self.rng.random() < epsilon:
            action = int(self.rng.integers(self.online.action_count))
            values = np.full(self.online.action_count, np.nan, dtype=np.float32)
            return action, values
        was_training = self.online.training
        self.online.eval()
        with torch.inference_mode():
            tensor = torch.from_numpy(np.asarray(state, dtype=np.float32)).reshape(1, -1)
            values_tensor = self.online(tensor)
            action = int(values_tensor.argmax(dim=1)[0])
            values = values_tensor[0].numpy().copy()
        self.online.train(was_training)
        self.last_action_values = values
        return action, values

    def diagnostic_action_values(
        self, state: np.ndarray, alpha: float
    ) -> tuple[np.ndarray, np.ndarray]:
        del alpha
        was_training = self.online.training
        self.online.eval()
        with torch.inference_mode():
            tensor = torch.from_numpy(np.asarray(state, dtype=np.float32)).reshape(1, -1)
            values = self.online(tensor)[0].numpy().copy()
        self.online.train(was_training)
        return values.copy(), values

    def update(self, replay: ReplayBuffer) -> UpdateMetrics:
        batch = replay.sample(int(self.config["batch_size"]))
        states = torch.from_numpy(np.ascontiguousarray(batch.states))
        actions = torch.from_numpy(np.ascontiguousarray(batch.actions)).long().reshape(-1, 1)
        rewards = torch.from_numpy(np.ascontiguousarray(batch.rewards)).float().reshape(-1, 1)
        next_states = torch.from_numpy(np.ascontiguousarray(batch.next_states))
        dones = torch.from_numpy(np.ascontiguousarray(batch.dones)).float().reshape(-1, 1)
        selected = self.online(states).gather(1, actions)
        with torch.no_grad():
            next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
            target = rewards + self.gamma * (1.0 - dones) * self.target(next_states).gather(1, next_actions)
        self.optimizer.zero_grad(set_to_none=True)
        error = target - selected
        loss = torch.nn.functional.smooth_l1_loss(selected, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("DQN loss is NaN or infinite")
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(self.online.parameters(), self.gradient_clip)
        self.optimizer.step()
        self.update_step += 1
        return UpdateMetrics(
            loss=float(loss.detach()),
            mean_abs_td_error=float(error.detach().abs().mean()),
            gradient_norm=float(gradient_norm),
            training_tau_min=float("nan"), training_tau_max=float("nan"),
            target_tau_min=float("nan"), target_tau_max=float("nan"),
        )

    def hard_update_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def state_dict(self) -> dict[str, Any]:
        return {
            "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(), "update_step": self.update_step,
            "numpy_rng": copy.deepcopy(self.rng.bit_generator.state),
            "torch_generator": self.torch_generator.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.update_step = int(state["update_step"])
        self.rng.bit_generator.state = copy.deepcopy(state["numpy_rng"])
        self.torch_generator.set_state(state["torch_generator"])


def build_agent(config: dict[str, Any], state_dimension: int, action_count: int):
    """Create the configured method behind one collection/training interface."""

    if config["method"] == "dqn":
        return DQNAgent(config, state_dimension, action_count)
    return TMIQNAgent(config, state_dimension, action_count)
