"""End-to-end CPU TMI-IQN collection, training, evaluation, logging, and resume."""

from __future__ import annotations

import copy
import csv
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from tmi_iqn.agent import UpdateMetrics, build_agent
from tmi_iqn.checkpoint import load_checkpoint, save_checkpoint
from tmi_iqn.config import make_environment_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.logging import (
    ExperimentLogger,
    create_run_directory,
    utc_now,
    write_run_metadata,
)
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.plots import generate_training_plots
from tmi_iqn.replay import ReplayBuffer
from tmi_iqn.risk import RiskSnapshot, TMIRiskTracker
from tmi_iqn.response_time import compute_response_time
from tmi_iqn.training_scenarios import (
    TrainingScenarioGenerator,
    apply_training_scenario,
    validate_training_scenario,
)


def configure_cpu(config: dict[str, Any]) -> dict[str, Any]:
    """Configure deterministic CPU execution and report numerical backends."""

    threads = max(1, int(config["cpu_threads"]))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(threads, 2)))
    except RuntimeError:
        # PyTorch permits setting inter-op threads only before parallel work starts.
        pass
    torch.set_default_dtype(torch.float32)
    return {
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "mkl": bool(torch.backends.mkl.is_available()),
        "openmp": bool(torch.backends.openmp.is_available()),
        "cuda": bool(torch.cuda.is_available()),
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epsilon_at(config: dict[str, Any], step: int) -> float:
    fraction = min(max(step, 0) / max(float(config["epsilon_decay"]), 1.0), 1.0)
    return float(
        config["epsilon_start"]
        + fraction * (config["epsilon_end"] - config["epsilon_start"])
    )


def _minimum_distance(observation) -> float:
    return min((target.distance for target in observation.targets), default=float("nan"))


def _finite_mean(values: list[float]) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


def _diagnostic_target_rows(
    observation, risk: RiskSnapshot, encounters: dict[str, str], max_targets: int
) -> list[dict[str, Any]]:
    """Preserve observation slots even if a diagnostic risk snapshot is missing one."""

    risk_by_id = {item.target_id: item for item in risk.targets}
    rows: list[dict[str, Any]] = []
    risk_fields = (
        "q",
        "q_hat",
        "omega",
        "omega_hat",
        "m_q",
        "m_omega",
        "m",
        "g_d",
        "g_q",
        "g_omega",
        "c",
        "h",
        "risk",
    )
    for slot in range(max_targets):
        if slot >= len(observation.targets):
            rows.append(
                {"target_id": None, "target_slot": slot, "target_mask": False}
            )
            continue
        target = observation.targets[slot]
        target_risk = risk_by_id.get(target.target_id)
        row = {
            "target_id": target.target_id,
            "target_slot": slot,
            "target_mask": True,
            "risk_available": target_risk is not None,
            "target_distance": target.distance,
            "relative_position": list(target.relative_position),
            "relative_velocity": list(target.relative_velocity),
            "colregs_encounter": encounters.get(target.target_id, "CLEAR"),
        }
        for field in risk_fields:
            output_field = "R_i" if field == "risk" else field
            row[output_field] = (
                None if target_risk is None else getattr(target_risk, field)
            )
        rows.append(row)
    return rows


class TMIExperiment:
    """One reproducible TMI-IQN training run."""

    def __init__(
        self,
        config: dict[str, Any],
        run_directory: str | Path | None = None,
        resume_checkpoint: str | Path | None = None,
    ):
        self.config = copy.deepcopy(config)
        if self.config["method"] == "cpa_iqn":
            raise NotImplementedError(
                "CPA-IQN is an optional disabled baseline; it is intentionally "
                "separate from the completed TMI-IQN path"
            )
        self.cpu = configure_cpu(self.config)
        seed_everything(int(self.config["seed"]))
        self.resume_checkpoint = (
            None if resume_checkpoint is None else Path(resume_checkpoint).resolve()
        )
        if run_directory is not None:
            self.run_directory = Path(run_directory).resolve()
        elif self.resume_checkpoint is not None:
            self.run_directory = self._find_run_directory(self.resume_checkpoint)
        else:
            self.run_directory = create_run_directory(self.config)
        self.environment_config = make_environment_config(self.config)
        self.env = TMIEnv(self.environment_config, seed=int(self.config["seed"]))
        self.scenario_generator = TrainingScenarioGenerator(
            self.config, int(self.config["seed"]) + 101
        )
        self.fixed_evaluation_scenarios = self._build_fixed_evaluation_scenarios()
        self.last_evaluation_by_family: dict[str, dict[str, float]] = {}
        validation_config = self.config["scenario_validation"]
        manifest_available = bool(self.scenario_generator.manifest_by_stage)
        if (
            bool(validation_config["require_manifest_for_formal"])
            and int(self.config["max_environment_steps"])
            > int(validation_config["validate_on_the_fly_below_steps"])
            and not manifest_available
        ):
            raise FileNotFoundError(
                "validated training scenario manifest is required before gate/formal training: "
                f"{validation_config['manifest_path']}"
            )
        self.logger = ExperimentLogger(
            self.run_directory, self.config, resume=self.resume_checkpoint is not None
        )
        self.vectorizer = SceneVectorizer(self.config)
        self.risk_tracker = TMIRiskTracker(self.config)
        self.agent = build_agent(
            self.config, self.vectorizer.state_dimension, self.env.action_size
        )
        self.replay = ReplayBuffer(
            int(self.config["replay_capacity"]),
            self.vectorizer.state_dimension,
            int(self.config["seed"]) + 47,
        )
        self.episode = 0
        self.global_step = 0
        self.epsilon = epsilon_at(self.config, 0)
        self.best_metrics = {
            "reward": -float("inf"),
            "success": -float("inf"),
            "safety": -float("inf"),
        }
        self.recent_rewards: deque[float] = deque(maxlen=100)
        self.recent_success: deque[float] = deque(maxlen=100)
        self.recent_collision: deque[float] = deque(maxlen=100)
        self.recent_distance: deque[float] = deque(maxlen=100)
        self.recent_path: deque[float] = deque(maxlen=100)
        self.recent_loss: deque[float] = deque(maxlen=100)
        self.start_time = utc_now()
        if self.resume_checkpoint is not None:
            payload = load_checkpoint(
                self.resume_checkpoint, self.agent, self.replay, self.risk_tracker
            )
            self.episode = int(payload["episode"])
            self.global_step = int(payload["global_step"])
            self.epsilon = float(payload["epsilon"])
            self.best_metrics = dict(payload["best_metrics"])
            scenario_state = payload.get("scenario_generator")
            if scenario_state is not None:
                self.scenario_generator.load_state_dict(scenario_state)
            else:
                self._reconstruct_scenario_generator_state()
        write_run_metadata(
            self.run_directory,
            self.config,
            "running",
            self.start_time,
            parent_checkpoint=(
                None if self.resume_checkpoint is None else str(self.resume_checkpoint)
            ),
        )

    def _build_fixed_evaluation_scenarios(self) -> tuple[Any, ...]:
        """Select a deterministic, family-balanced evaluation suite from the manifest."""

        requested = int(self.config["eval_episodes"])
        by_family: dict[str, list[Any]] = {}
        for scenarios in self.scenario_generator.manifest_by_stage.values():
            for scenario in scenarios:
                by_family.setdefault(scenario.metadata.scenario_family, []).append(scenario)
        if not by_family:
            return ()
        for scenarios in by_family.values():
            scenarios.sort(key=lambda item: item.metadata.scenario_id)
        families = sorted(by_family)
        selected: list[Any] = []
        offsets = {family: 0 for family in families}
        while len(selected) < requested:
            added = False
            for family in families:
                index = offsets[family]
                if index < len(by_family[family]):
                    selected.append(by_family[family][index])
                    offsets[family] += 1
                    added = True
                    if len(selected) >= requested:
                        break
            if not added:
                break
        return tuple(selected)

    @staticmethod
    def _find_run_directory(checkpoint: Path) -> Path:
        for parent in checkpoint.parents:
            if (parent / "config.yaml").exists() and (parent / "metrics").is_dir():
                return parent
        raise ValueError("resume checkpoint is not inside a TMI run directory")

    def _save(self, name: str) -> Path:
        destination = self.run_directory / "checkpoints" / name
        save_checkpoint(
            destination,
            self.agent,
            self.replay,
            self.risk_tracker,
            self.config,
            self.episode,
            self.global_step,
            self.epsilon,
            self.best_metrics,
            self.scenario_generator,
        )
        return destination

    def _reconstruct_scenario_generator_state(self) -> None:
        """Rebuild pre-v2 sampler state from factual episode logs, with verification."""

        path = self.run_directory / "metrics" / "train_episodes.csv"
        if not path.is_file():
            raise ValueError(
                "checkpoint lacks scenario RNG state and train_episodes.csv is unavailable"
            )
        with path.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) < self.episode:
            raise ValueError(
                "checkpoint lacks scenario RNG state and episode log is incomplete"
            )
        for row in rows[: self.episode]:
            scenario = self.scenario_generator.sample(int(row["global_step_start"]))
            if scenario.metadata.scenario_id != row["scenario_id"]:
                raise ValueError(
                    "cannot reconstruct scenario RNG state: logged scenario sequence differs"
                )

    def _log_update(self, metrics: UpdateMetrics) -> None:
        self.recent_loss.append(metrics.loss)
        moving = float(np.mean(self.recent_loss))
        row = {
            "update_step": self.agent.update_step,
            "global_step": self.global_step,
            "loss": metrics.loss,
            "loss_moving_average": moving,
            "mean_abs_td_error": metrics.mean_abs_td_error,
            "gradient_norm": metrics.gradient_norm,
            "learning_rate": self.agent.optimizer.param_groups[0]["lr"],
            "replay_size": len(self.replay),
        }
        self.logger.write("train_updates", row)
        self.logger.scalar("optim/quantile_huber_loss", metrics.loss, self.global_step)
        self.logger.scalar("optim/loss_moving_average", moving, self.global_step)
        self.logger.scalar("optim/mean_abs_td_error", metrics.mean_abs_td_error, self.global_step)
        self.logger.scalar("optim/gradient_norm", metrics.gradient_norm, self.global_step)
        self.logger.scalar("optim/learning_rate", row["learning_rate"], self.global_step)
        self.logger.scalar("optim/replay_size", len(self.replay), self.global_step)

    def _evaluate(self, count: int) -> dict[str, float]:
        """Evaluate with complete global RNG isolation from later collection."""

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        try:
            return self._evaluate_isolated(count)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)

    def _evaluate_isolated(self, count: int) -> dict[str, float]:
        rewards: list[float] = []
        successes: list[float] = []
        collisions: list[float] = []
        distances: list[float] = []
        paths: list[float] = []
        navigation_times: list[float] = []
        cumulative_turns: list[float] = []
        cumulative_speed_changes: list[float] = []
        intrusions: list[float] = []
        colregs: list[float] = []
        responses: list[float] = []
        family_rows: dict[str, dict[str, list[float]]] = {}
        for index in range(count):
            scenario = (
                self.fixed_evaluation_scenarios[index % len(self.fixed_evaluation_scenarios)]
                if self.fixed_evaluation_scenarios
                else None
            )
            environment_config = (
                self.environment_config
                if scenario is None
                else apply_training_scenario(self.environment_config, scenario)
            )
            env = TMIEnv(
                environment_config,
                seed=int(self.config["seed"]) + 10000 + index,
            )
            risk_tracker = TMIRiskTracker(self.config)
            observation, _ = env.reset(seed=int(self.config["seed"]) + 10000 + index)
            risk = risk_tracker.evaluate(observation)
            state = self.vectorizer.encode(observation)
            reward_total = 0.0
            minimum = _minimum_distance(observation)
            previous_position = np.asarray(observation.ownship[:2])
            path_length = 0.0
            cumulative_turn = 0.0
            cumulative_speed_change = 0.0
            intrusion_steps = 0
            violation_steps = 0
            steps = 0
            response_trace: list[dict[str, Any]] = []
            while True:
                action, _ = self.agent.select_action(state, risk.alpha, epsilon=0.0)
                response_trace.append(
                    {
                        "action": int(action),
                        "q": max((item.q for item in risk.targets), default=float("nan")),
                        "omega": min(
                            (abs(item.omega) for item in risk.targets),
                            default=float("nan"),
                        ),
                        "maximum_closing_rate": max(
                            (item.q for item in risk.targets), default=float("nan")
                        ),
                        "minimum_abs_los_rate": min(
                            (abs(item.omega) for item in risk.targets),
                            default=float("nan"),
                        ),
                        "predicted_minimum_distance": min(
                            (item.dcpa for item in observation.encounters),
                            default=float("nan"),
                        ),
                        "minimum_distance": _minimum_distance(observation),
                    }
                )
                result = env.step(action)
                next_observation = result.observation
                risk = risk_tracker.evaluate(next_observation)
                state = self.vectorizer.encode(next_observation)
                reward_total += result.navigation_reward - float(
                    self.config["reward_safety_cost_scale"]
                ) * result.actual_safety_cost
                current_position = np.asarray(next_observation.ownship[:2])
                path_length += float(np.linalg.norm(current_position - previous_position))
                previous_position = current_position
                cumulative_turn += (
                    abs(result.info.action.applied_yaw_rate_command)
                    * env.dt
                    * env.substeps
                )
                cumulative_speed_change += abs(
                    result.info.action.applied_longitudinal_command
                    - result.info.action.previous_longitudinal_command
                )
                distance = _minimum_distance(next_observation)
                if np.isfinite(distance):
                    minimum = min(minimum, distance) if np.isfinite(minimum) else distance
                intrusion_steps += int(result.info.safety.ship_domain_intrusion > 0.0)
                violation_steps += int(result.info.colregs_violation_score > 0.5)
                steps += 1
                if result.terminated or result.truncated:
                    rewards.append(reward_total)
                    successes.append(float(result.info.termination_reason == "goal"))
                    collisions.append(float(result.info.termination_reason == "collision"))
                    distances.append(minimum)
                    paths.append(path_length)
                    navigation_times.append(steps * env.dt * env.substeps)
                    cumulative_turns.append(cumulative_turn)
                    cumulative_speed_changes.append(cumulative_speed_change)
                    intrusions.append(intrusion_steps / max(steps, 1))
                    colregs.append(violation_steps / max(steps, 1))
                    event = (
                        None
                        if scenario is None
                        else scenario.metadata.maneuver_trigger_step
                    )
                    response = compute_response_time(
                        response_trace,
                        event,
                        env.dt * env.substeps,
                        self.config.get(
                            "multitarget_gate",
                            {
                                "minimum_persistent_action_steps": 2,
                                "effective_response_window_steps": 5,
                                "minimum_closing_rate_improvement": 0.05,
                                "minimum_los_rate_improvement": 0.01,
                                "minimum_predicted_distance_improvement": 0.15,
                                "minimum_distance_trend_improvement": 0.05,
                            },
                        ),
                    )
                    responses.append(
                        float("nan")
                        if response.first_action_response_time is None
                        else response.first_action_response_time
                    )
                    family = (
                        "legacy_fixed"
                        if scenario is None
                        else scenario.metadata.scenario_family
                    )
                    buckets = family_rows.setdefault(
                        family,
                        {
                            "reward": [], "success_rate": [], "collision_rate": [],
                            "min_distance": [], "path_length": [],
                            "navigation_time": [], "cumulative_turn": [],
                            "cumulative_speed_change": [],
                            "safety_domain_intrusion_rate": [],
                            "colregs_violation_rate": [],
                        },
                    )
                    buckets["reward"].append(reward_total)
                    buckets["success_rate"].append(successes[-1])
                    buckets["collision_rate"].append(collisions[-1])
                    buckets["min_distance"].append(minimum)
                    buckets["path_length"].append(path_length)
                    buckets["navigation_time"].append(navigation_times[-1])
                    buckets["cumulative_turn"].append(cumulative_turns[-1])
                    buckets["cumulative_speed_change"].append(
                        cumulative_speed_changes[-1]
                    )
                    buckets["safety_domain_intrusion_rate"].append(intrusions[-1])
                    buckets["colregs_violation_rate"].append(colregs[-1])
                    break
        self.last_evaluation_by_family = {
            family: {
                "episodes": float(len(values["reward"])),
                **{name: _finite_mean(series) for name, series in values.items()},
            }
            for family, values in family_rows.items()
        }
        return {
            "reward": _finite_mean(rewards),
            "success_rate": _finite_mean(successes),
            "collision_rate": _finite_mean(collisions),
            "min_distance": _finite_mean(distances),
            "path_length": _finite_mean(paths),
            "navigation_time": _finite_mean(navigation_times),
            "cumulative_turn": _finite_mean(cumulative_turns),
            "cumulative_speed_change": _finite_mean(cumulative_speed_changes),
            "response_time": _finite_mean(responses),
            "safety_domain_intrusion_rate": _finite_mean(intrusions),
            "colregs_violation_rate": _finite_mean(colregs),
        }

    def _record_evaluation(self, metrics: dict[str, float], count: int) -> None:
        row = {
            "episode": self.episode,
            "global_step": self.global_step,
            "episodes": count,
            **metrics,
        }
        self.logger.write("evaluations", row)
        for family, family_metrics in sorted(self.last_evaluation_by_family.items()):
            self.logger.write(
                "evaluation_by_family",
                {
                    "episode": self.episode,
                    "global_step": self.global_step,
                    "scenario_family": family,
                    **family_metrics,
                },
            )
            for name, value in family_metrics.items():
                if name != "episodes" and np.isfinite(value):
                    self.logger.scalar(
                        f"eval_family/{family}/{name}", value, self.global_step
                    )
        for name, value in metrics.items():
            if np.isfinite(value):
                self.logger.scalar(f"eval/{name}", value, self.global_step)
        safety_score = metrics["success_rate"] - metrics["collision_rate"]
        candidates = {
            "best_reward.pt": ("reward", metrics["reward"]),
            "best_success.pt": ("success", metrics["success_rate"]),
            "best_safety.pt": ("safety", safety_score),
        }
        for filename, (key, score) in candidates.items():
            if score > self.best_metrics[key]:
                self.best_metrics[key] = score
                self._save(filename)
        self.logger.write(
            "checkpoint_scores",
            {
                "episode": self.episode,
                "global_step": self.global_step,
                "checkpoint": "last.pt",
                "reward": metrics["reward"],
                "success_rate": metrics["success_rate"],
                "collision_rate": metrics["collision_rate"],
                "safety_score": safety_score,
            },
        )

    def train(self) -> dict[str, Any]:
        """Train to an exact environment-transition budget with safe checkpoints."""

        total_steps = int(self.config["max_environment_steps"])
        max_episodes = int(self.config["max_episodes"])
        next_eval_step = (
            self.global_step // int(self.config["eval_interval_steps"]) + 1
        ) * int(self.config["eval_interval_steps"])
        next_checkpoint_step = (
            self.global_step // int(self.config["checkpoint_interval_steps"]) + 1
        ) * int(self.config["checkpoint_interval_steps"])
        progress = tqdm(
            total=total_steps,
            initial=min(self.global_step, total_steps),
            desc="TMI-IQN environment steps",
            unit="step",
            dynamic_ncols=True,
        )
        status = "completed"
        try:
            while self.global_step < total_steps and self.episode < max_episodes:
                episode_start = time.perf_counter()
                global_step_start = self.global_step
                updates_start = self.agent.update_step
                scenario = self.scenario_generator.sample(self.global_step)
                if not self.scenario_generator.manifest_by_stage:
                    for attempt in range(50):
                        scenario, validation = validate_training_scenario(
                            self.environment_config,
                            scenario,
                            self.config,
                            seed=int(self.config["seed"]) + self.episode * 100 + attempt,
                        )
                        if validation.potential_conflict and validation.solvable:
                            break
                        scenario = self.scenario_generator.sample(self.global_step)
                    else:
                        raise RuntimeError(
                            "unable to sample a conflict-valid and solvable training scenario; "
                            "run the 5000-scenario audit before longer training"
                        )
                self.env = TMIEnv(
                    apply_training_scenario(self.environment_config, scenario),
                    seed=int(self.config["seed"]) + self.episode,
                )
                self.risk_tracker.reset()
                observation, _ = self.env.reset(
                    seed=int(self.config["seed"]) + self.episode
                )
                risk = self.risk_tracker.evaluate(observation)
                state = self.vectorizer.encode(observation)
                position = np.asarray(observation.ownship[:2])
                reward_total = 0.0
                path_length = 0.0
                minimum_distance = _minimum_distance(observation)
                cumulative_turn = 0.0
                cumulative_speed_change = 0.0
                risks: list[RiskSnapshot] = []
                alphas: list[float] = []
                end_result = None
                episode_steps = 0
                intrusion_steps = 0
                diagnostic_config = self.config.get("multitarget_diagnostics", {})
                diagnostic_enabled = bool(diagnostic_config.get("enabled", False)) and (
                    scenario.metadata.scenario_family
                    in set(diagnostic_config.get("families", ()))
                )
                diagnostic_interval = max(
                    1, int(diagnostic_config.get("step_log_interval", 1))
                )
                previous_max_risk_id: str | None = None
                risk_target_switch_count = 0
                training_response_trace: list[dict[str, Any]] = []
                for _ in range(scenario.max_steps):
                    self.epsilon = epsilon_at(self.config, self.global_step)
                    diagnostic_values = None
                    if diagnostic_enabled and episode_steps % diagnostic_interval == 0:
                        diagnostic_values = self.agent.diagnostic_action_values(
                            state, risk.alpha
                        )
                    action, _ = self.agent.select_action(state, risk.alpha, self.epsilon)
                    training_response_trace.append(
                        {
                            "action": int(action),
                            "maximum_closing_rate": max(
                                (item.q for item in risk.targets),
                                default=float("nan"),
                            ),
                            "minimum_abs_los_rate": min(
                                (abs(item.omega) for item in risk.targets),
                                default=float("nan"),
                            ),
                            "predicted_minimum_distance": min(
                                (item.dcpa for item in observation.encounters),
                                default=float("nan"),
                            ),
                            "minimum_distance": _minimum_distance(observation),
                        }
                    )
                    trigger = scenario.metadata.maneuver_trigger_step
                    event_now = trigger is not None and self.env.episode_step == trigger
                    before_event = None
                    if event_now:
                        before_event = {
                            target.target_id: {
                                "heading": float(target.heading),
                                "speed": float(target.speed),
                                "velocity": [
                                    float(value)
                                    for value in target.ground_velocity(self.env.current)
                                ],
                            }
                            for target in self.env.targets
                        }
                    result = self.env.step(action)
                    if event_now:
                        self.logger.write_scenario_event(
                            {
                                "episode": self.episode + 1,
                                "global_step": self.global_step,
                                "scenario_id": scenario.metadata.scenario_id,
                                "scenario_family": scenario.metadata.scenario_family,
                                "trigger_step": trigger,
                                "maneuver_type": scenario.metadata.maneuver_type,
                                "maneuver_direction": scenario.metadata.maneuver_direction,
                                "maneuver_is_dangerous": scenario.metadata.maneuver_is_dangerous,
                                "before": before_event,
                                "after": {
                                    target.target_id: {
                                        "heading": float(target.heading),
                                        "speed": float(target.speed),
                                        "velocity": [
                                            float(value)
                                            for value in target.ground_velocity(self.env.current)
                                        ],
                                        "applied_acceleration": float(
                                            target._last_behavior_command.acceleration
                                        ),
                                        "applied_yaw_rate": float(
                                            target._last_behavior_command.yaw_rate
                                        ),
                                    }
                                    for target in self.env.targets
                                },
                            }
                        )
                    if diagnostic_values is not None:
                        full_values, lower_values = diagnostic_values
                        encounters = {
                            item.target_id: item.encounter
                            for item in observation.encounters
                        }
                        ranking = sorted(
                            risk.targets,
                            key=lambda item: (-item.risk, item.target_id),
                        )
                        maximum = ranking[0] if ranking else None
                        maximum_id = None if maximum is None else maximum.target_id
                        if (
                            previous_max_risk_id is not None
                            and maximum_id is not None
                            and maximum_id != previous_max_risk_id
                        ):
                            risk_target_switch_count += 1
                        if maximum_id is not None:
                            previous_max_risk_id = maximum_id
                        target_rows = _diagnostic_target_rows(
                            observation,
                            risk,
                            encounters,
                            int(self.config["max_targets"]),
                        )
                        collision_target_id = None
                        if result.info.termination_reason == "collision":
                            collision_target_id = min(
                                self.env.targets,
                                key=lambda target: float(
                                    np.linalg.norm(
                                        target.position - self.env.ownship.position
                                    )
                                ),
                            ).target_id
                        selected_spec = self.env.action_space.decode(action)
                        self.logger.write_multitarget_step(
                            {
                                "episode_seed": int(self.config["seed"])
                                + self.episode,
                                "scenario_seed": scenario.metadata.scenario_seed,
                                "scenario_id": scenario.metadata.scenario_id,
                                "scenario_family": scenario.metadata.scenario_family,
                                "step": episode_steps,
                                "global_step": self.global_step,
                                "targets": target_rows,
                                "max_risk_target_id": maximum_id,
                                "max_risk_target_slot": next(
                                    (
                                        item["target_slot"]
                                        for item in target_rows
                                        if item.get("target_id") == maximum_id
                                    ),
                                    None,
                                ),
                                "R": risk.risk,
                                "alpha": risk.alpha,
                                "risk_ranking": [item.target_id for item in ranking],
                                "risk_margin_top1_top2": (
                                    ranking[0].risk - ranking[1].risk
                                    if len(ranking) >= 2
                                    else None
                                ),
                                "risk_target_switch_count": risk_target_switch_count,
                                "full_distribution_mean_q": [
                                    float(value) for value in full_values
                                ],
                                "lower_tail_q": [
                                    float(value) for value in lower_values
                                ],
                                "action_ranking": [
                                    int(index) for index in np.argsort(-lower_values)
                                ],
                                "selected_action": int(action),
                                "requested_heading_command": float(
                                    selected_spec.yaw_rate_command
                                ),
                                "requested_speed_command": float(
                                    selected_spec.longitudinal_command
                                ),
                                "applied_heading_command": float(
                                    result.info.action.applied_yaw_rate_command
                                ),
                                "applied_speed_command": float(
                                    result.info.action.applied_longitudinal_command
                                ),
                                "epsilon": self.epsilon,
                                "collision_target_id": collision_target_id,
                                "minimum_distance": _minimum_distance(
                                    result.observation
                                ),
                                "safety_domain_intrusion": bool(
                                    result.info.safety.ship_domain_intrusion > 0.0
                                ),
                            }
                        )
                    next_observation = result.observation
                    next_risk = self.risk_tracker.evaluate(next_observation)
                    next_state = self.vectorizer.encode(next_observation)
                    learning_reward = result.navigation_reward - float(
                        self.config["reward_safety_cost_scale"]
                    ) * result.actual_safety_cost
                    done = result.terminated or (
                        result.truncated and not self.config["bootstrap_on_truncation"]
                    )
                    self.replay.add(
                        state,
                        action,
                        learning_reward,
                        next_state,
                        risk.alpha,
                        next_risk.alpha,
                        done,
                        risk.risk,
                        risk.mean_m,
                        risk.mean_c,
                        risk.mean_h,
                    )
                    reward_total += learning_reward
                    current_position = np.asarray(next_observation.ownship[:2])
                    path_length += float(np.linalg.norm(current_position - position))
                    position = current_position
                    current_minimum = _minimum_distance(next_observation)
                    if np.isfinite(current_minimum):
                        minimum_distance = (
                            min(minimum_distance, current_minimum)
                            if np.isfinite(minimum_distance)
                            else current_minimum
                        )
                    cumulative_turn += abs(result.info.action.applied_yaw_rate_command) * self.env.dt * self.env.substeps
                    cumulative_speed_change += abs(
                        result.info.action.applied_longitudinal_command
                        - result.info.action.previous_longitudinal_command
                    )
                    intrusion_steps += int(
                        result.info.safety.ship_domain_intrusion > 0.0
                    )
                    risks.append(risk)
                    alphas.append(risk.alpha)
                    observation, state, risk = next_observation, next_state, next_risk
                    self.global_step += 1
                    episode_steps += 1
                    if (
                        self.global_step >= int(self.config["warmup_steps"])
                        and self.global_step % int(self.config["train_frequency"]) == 0
                        and len(self.replay) >= int(self.config["batch_size"])
                    ):
                        for _ in range(int(self.config["gradient_steps"])):
                            self._log_update(self.agent.update(self.replay))
                    if self.global_step % int(self.config["target_update_interval"]) == 0:
                        self.agent.hard_update_target()
                    end_result = result
                    if result.terminated or result.truncated:
                        break
                    if self.global_step >= total_steps:
                        break
                self.episode += 1
                elapsed = max(time.perf_counter() - episode_start, 1e-9)
                success = float(end_result is not None and end_result.info.termination_reason == "goal")
                collision = float(end_result is not None and end_result.info.termination_reason == "collision")
                timeout = float(end_result is not None and end_result.info.termination_reason == "time_limit")
                alpha_values = alphas or [1.0]
                risk_values = [item.risk for item in risks] or [0.0]
                self.recent_rewards.append(reward_total)
                self.recent_success.append(success)
                self.recent_collision.append(collision)
                self.recent_distance.append(minimum_distance)
                self.recent_path.append(path_length)
                training_response = compute_response_time(
                    training_response_trace,
                    scenario.metadata.maneuver_trigger_step,
                    self.env.dt * self.env.substeps,
                    self.config.get(
                        "multitarget_gate",
                        {
                            "minimum_persistent_action_steps": 2,
                            "effective_response_window_steps": 5,
                            "minimum_closing_rate_improvement": 0.05,
                            "minimum_los_rate_improvement": 0.01,
                            "minimum_predicted_distance_improvement": 0.15,
                            "minimum_distance_trend_improvement": 0.05,
                        },
                    ),
                )
                episode_row = {
                    "episode": self.episode,
                    "global_step": self.global_step,
                    "global_step_start": global_step_start,
                    "global_step_end": self.global_step,
                    "environment_steps_this_episode": episode_steps,
                    "optimization_updates": self.agent.update_step - updates_start,
                    "wall_clock_time": elapsed,
                    "reward": reward_total,
                    "episode_length": episode_steps,
                    "success": success,
                    "collision": collision,
                    "timeout": timeout,
                    "min_distance": minimum_distance,
                    "path_length": path_length,
                    "navigation_time": episode_steps * self.env.dt * self.env.substeps,
                    "cumulative_turn": cumulative_turn,
                    "cumulative_speed_change": cumulative_speed_change,
                    "mean_alpha": float(np.mean(alpha_values)),
                    "min_alpha": float(np.min(alpha_values)),
                    "max_alpha": float(np.max(alpha_values)),
                    "mean_R": float(np.mean(risk_values)),
                    "mean_m": float(np.mean([item.mean_m for item in risks])) if risks else 0.0,
                    "mean_c": float(np.mean([item.mean_c for item in risks])) if risks else 0.0,
                    "mean_h": float(np.mean([item.mean_h for item in risks])) if risks else 0.0,
                    "epsilon": self.epsilon,
                    "steps_per_second": episode_steps / elapsed,
                    **scenario.metadata.to_dict(),
                    "pre_maneuver_reference_action": training_response.pre_maneuver_reference_action,
                    "first_action_change_step": training_response.first_action_change_step,
                    "first_action_response_time": training_response.first_action_response_time,
                    "effective_response_step": training_response.effective_response_step,
                    "effective_response_time": training_response.effective_response_time,
                    "response_success": training_response.response_success,
                    "safety_domain_intrusion": intrusion_steps,
                }
                self.logger.write("train_episodes", episode_row)
                activation = float(np.mean(np.asarray(risk_values) > float(self.config["risk_activation_threshold"])))
                risk_row = {
                    "episode": self.episode,
                    "global_step": self.global_step,
                    "m_q_mean": float(np.mean([item.mean_m_q for item in risks])) if risks else 0.0,
                    "m_omega_mean": float(np.mean([item.mean_m_omega for item in risks])) if risks else 0.0,
                    "m_mean": episode_row["mean_m"],
                    "base_threat_c": episode_row["mean_c"],
                    "innovation_threat_h": episode_row["mean_h"],
                    "risk_R": episode_row["mean_R"],
                    "alpha_mean": episode_row["mean_alpha"],
                    "alpha_min": episode_row["min_alpha"],
                    "alpha_max": episode_row["max_alpha"],
                    "risk_activation_rate": activation,
                }
                self.logger.write("risk_statistics", risk_row)
                scalar_map = {
                    "train/episode_reward": reward_total,
                    "train/reward_moving_average": float(np.mean(self.recent_rewards)),
                    "train/episode_length": episode_steps,
                    "train/success_rate": float(np.mean(self.recent_success)),
                    "train/collision_rate": float(np.mean(self.recent_collision)),
                    "train/min_distance": minimum_distance,
                    "train/path_length": path_length,
                    "train/navigation_time": episode_row["navigation_time"],
                    "train/epsilon": self.epsilon,
                    "train/steps_per_second": episode_row["steps_per_second"],
                    "tmi/m_q_mean": risk_row["m_q_mean"],
                    "tmi/m_omega_mean": risk_row["m_omega_mean"],
                    "tmi/m_mean": risk_row["m_mean"],
                    "tmi/base_threat_c": risk_row["base_threat_c"],
                    "tmi/innovation_threat_h": risk_row["innovation_threat_h"],
                    "tmi/risk_R": risk_row["risk_R"],
                    "tmi/alpha": risk_row["alpha_mean"],
                    "tmi/alpha_min": risk_row["alpha_min"],
                    "tmi/alpha_max": risk_row["alpha_max"],
                    "tmi/risk_activation_rate": activation,
                }
                for tag, value in scalar_map.items():
                    if np.isfinite(value):
                        self.logger.scalar(tag, float(value), self.global_step)
                if self.global_step >= next_eval_step:
                    self._record_evaluation(
                        self._evaluate(int(self.config["eval_episodes"])),
                        int(self.config["eval_episodes"]),
                    )
                    while next_eval_step <= self.global_step:
                        next_eval_step += int(self.config["eval_interval_steps"])
                if self.global_step >= next_checkpoint_step:
                    self._save(f"periodic/step_{self.global_step:09d}.pt")
                    self._save("last.pt")
                    while next_checkpoint_step <= self.global_step:
                        next_checkpoint_step += int(
                            self.config["checkpoint_interval_steps"]
                        )
                if self.episode % int(self.config["plot_interval"]) == 0:
                    self.logger.flush()
                    if bool(self.config.get("generate_plots", True)):
                        generate_training_plots(self.run_directory)
                progress.update(episode_steps)
                progress.set_postfix(
                    step=self.global_step,
                    sps=f"{episode_row['steps_per_second']:.1f}",
                    reward=f"{reward_total:.2f}",
                    avg100=f"{np.mean(self.recent_rewards):.2f}",
                    succ=f"{np.mean(self.recent_success):.2f}",
                    coll=f"{np.mean(self.recent_collision):.2f}",
                    dmin=f"{_finite_mean(list(self.recent_distance)):.2f}",
                    path=f"{_finite_mean(list(self.recent_path)):.2f}",
                    eps=f"{self.epsilon:.3f}",
                    lr=f"{self.agent.optimizer.param_groups[0]['lr']:.1e}",
                    replay=len(self.replay),
                    loss=(f"{self.recent_loss[-1]:.4f}" if self.recent_loss else "n/a"),
                    alpha=f"{episode_row['mean_alpha']:.3f}",
                    risk=f"{episode_row['mean_R']:.3f}",
                    m=f"{episode_row['mean_m']:.3f}",
                    family=scenario.metadata.scenario_family,
                )
            if self.global_step < total_steps:
                status = "max_episodes_reached"
            self._save("last.pt")
            self.logger.flush()
            produced = (
                generate_training_plots(self.run_directory)
                if bool(self.config.get("generate_plots", True))
                else []
            )
        except KeyboardInterrupt:
            status = "interrupted"
            self._save("interrupt.pt")
            self.logger.flush()
            produced = (
                generate_training_plots(self.run_directory)
                if bool(self.config.get("generate_plots", True))
                else []
            )
        except Exception:
            status = "failed"
            try:
                self._save("failure.pt")
                self.logger.flush()
            finally:
                write_run_metadata(
                    self.run_directory,
                    self.config,
                    status,
                    self.start_time,
                    utc_now(),
                    None if self.resume_checkpoint is None else str(self.resume_checkpoint),
                )
                self.logger.close()
                progress.close()
            raise
        finally:
            progress.close()
        write_run_metadata(
            self.run_directory,
            self.config,
            status,
            self.start_time,
            utc_now(),
            None if self.resume_checkpoint is None else str(self.resume_checkpoint),
        )
        self.logger.close()
        return {
            "status": status,
            "run_directory": str(self.run_directory),
            "episode": self.episode,
            "global_step": self.global_step,
            "updates": self.agent.update_step,
            "replay_size": len(self.replay),
            "plots": [str(path) for path in produced],
            "cpu": self.cpu,
        }
