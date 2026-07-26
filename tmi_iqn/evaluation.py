"""Scenario evaluation, maritime metrics, aligned-history evidence, and reports."""

from __future__ import annotations

import csv
import copy
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from acbr_siqn.environment.contracts import SceneObservation, TargetObservation
from tmi_iqn.agent import build_agent
from tmi_iqn.checkpoint import load_checkpoint
from tmi_iqn.config import make_environment_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.replay import ReplayBuffer
from tmi_iqn.risk import TMIRiskTracker
from tmi_iqn.response_time import compute_response_time
from tmi_iqn.scenarios import (
    ScenarioDefinition,
    apply_scenario,
    materialize_scenario,
)
from tmi_iqn.visualization import plot_tmi_mechanism, plot_trajectory, save_animation


@dataclass(frozen=True)
class EpisodeMetrics:
    method: str
    scenario: str
    category: str
    seed: int
    reward: float
    success: float
    collision: float
    timeout: float
    minimum_distance: float
    safety_domain_intrusion_rate: float
    safety_domain_intrusion_duration: float
    post_maneuver_collision: float
    response_time: float
    post_maneuver_minimum_distance: float
    response_success: float
    navigation_time: float
    path_length: float
    average_speed: float
    cumulative_turn: float
    cumulative_speed_change: float
    action_switch_count: int
    colregs_violation_rate: float
    correct_initial_maneuver: float
    emergency_rule_deviation_rate: float
    effective_response_time: float
    risk_target_switch_count: int
    reverse_action_switch_count: int
    heading_command_sign_flips: int
    speed_command_sign_flips: int
    action_oscillation_rate: float
    collision_target_id: str | None


def _max_target(snapshot):
    return max(snapshot.targets, key=lambda item: item.risk, default=None)


class ScenarioEvaluator:
    """Evaluate one frozen TMI-IQN checkpoint across deterministic scenario suites."""

    def __init__(
        self, checkpoint: str | Path, gate_config: dict[str, Any] | None = None
    ):
        self.checkpoint = Path(checkpoint).resolve()
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.config = dict(payload["config"])
        if gate_config is not None:
            for key in (
                "multitarget_scenarios",
                "multitarget_gate",
                "action_space",
            ):
                if key in gate_config:
                    self.config[key] = copy.deepcopy(gate_config[key])
        self.environment_config = make_environment_config(self.config)
        prototype = TMIEnv(self.environment_config, seed=int(self.config["seed"]))
        self.vectorizer = SceneVectorizer(self.config)
        self.agent = build_agent(
            self.config, self.vectorizer.state_dimension, prototype.action_size
        )
        replay = ReplayBuffer(
            int(self.config["replay_capacity"]),
            self.vectorizer.state_dimension,
            int(self.config["seed"]) + 47,
        )
        tracker = TMIRiskTracker(self.config)
        load_checkpoint(self.checkpoint, self.agent, replay, tracker)
        self.agent.online.eval()

    def run_episode(
        self, scenario: ScenarioDefinition, seed: int
    ) -> tuple[EpisodeMetrics, dict[str, Any]]:
        env_config = apply_scenario(self.environment_config, scenario)
        env = TMIEnv(env_config, seed=seed)
        tracker = TMIRiskTracker(self.config)
        observation, _ = env.reset(seed=seed)
        risk = tracker.evaluate(observation)
        state = self.vectorizer.encode(observation)
        reward = 0.0
        minimum_distance = min(
            (target.distance for target in observation.targets), default=float("nan")
        )
        path_length = 0.0
        previous_position = np.asarray(observation.ownship[:2], dtype=np.float64)
        previous_command = (0.0, 0.0)
        cumulative_turn = 0.0
        cumulative_speed_change = 0.0
        switches = 0
        intrusion_steps = 0
        colregs_violations = 0
        emergency_deviations = 0
        trace_steps: list[dict[str, Any]] = []
        termination = "normal"
        previous_risk_target: str | None = None
        risk_target_switches = 0
        requested_actions: list[int] = []
        applied_yaw_commands: list[float] = []
        applied_speed_commands: list[float] = []
        collision_target_id: str | None = None
        for step_index in range(scenario.max_steps):
            full_q_values, lower_q_values = self.agent.diagnostic_action_values(
                state, risk.alpha
            )
            action, q_values = self.agent.select_action(state, risk.alpha, epsilon=0.0)
            principal = _max_target(risk)
            principal_id = None if principal is None else principal.target_id
            if (
                previous_risk_target is not None
                and principal_id is not None
                and principal_id != previous_risk_target
            ):
                risk_target_switches += 1
            if principal_id is not None:
                previous_risk_target = principal_id
            risk_by_id = {item.target_id: item for item in risk.targets}
            encounters = {item.target_id: item.encounter for item in observation.encounters}
            target_diagnostics = []
            for slot, target in enumerate(observation.targets):
                target_risk = risk_by_id[target.target_id]
                target_diagnostics.append(
                    {
                        "target_id": target.target_id,
                        "target_slot": slot,
                        "target_mask": True,
                        "target_distance": float(target.distance),
                        "relative_position": list(target.relative_position),
                        "relative_velocity": list(target.relative_velocity),
                        "colregs_encounter": encounters.get(target.target_id, "CLEAR"),
                        "q": target_risk.q,
                        "q_hat": target_risk.q_hat,
                        "omega": target_risk.omega,
                        "omega_hat": target_risk.omega_hat,
                        "m_q": target_risk.m_q,
                        "m_omega": target_risk.m_omega,
                        "m": target_risk.m,
                        "g_d": target_risk.g_d,
                        "g_q": target_risk.g_q,
                        "g_omega": target_risk.g_omega,
                        "c": target_risk.c,
                        "h": target_risk.h,
                        "R_i": target_risk.risk,
                    }
                )
            ranking = sorted(
                ((item.target_id, item.risk) for item in risk.targets),
                key=lambda item: (-item[1], item[0]),
            )
            top_margin = (
                float(ranking[0][1] - ranking[1][1])
                if len(ranking) >= 2
                else float("nan")
            )
            predicted_minimum = min(
                (item.dcpa for item in observation.encounters), default=float("nan")
            )
            action_spec = env.action_space.decode(action)
            trace_steps.append(
                {
                    "step": step_index,
                    "time": step_index * env.dt * env.substeps,
                    "ownship_position": [float(env.ownship.x), float(env.ownship.y)],
                    "ownship_heading": float(env.ownship.heading),
                    "ownship_speed": float(env.ownship.speed),
                    "target_positions": {
                        target.target_id: [float(target.x), float(target.y)]
                        for target in env.targets
                    },
                    "target_headings": {
                        target.target_id: float(target.heading) for target in env.targets
                    },
                    "action": int(action),
                    "action_q_values": [float(value) for value in q_values],
                    "full_distribution_mean_q": [float(value) for value in full_q_values],
                    "lower_tail_q": [float(value) for value in lower_q_values],
                    "action_ranking": [
                        int(index) for index in np.argsort(-lower_q_values)
                    ],
                    "selected_action": int(action),
                    "heading_command": float(action_spec.yaw_rate_command),
                    "speed_command": float(action_spec.longitudinal_command),
                    "epsilon": 0.0,
                    "target_id": principal_id,
                    "max_risk_target_id": principal_id,
                    "max_risk_target_slot": next(
                        (
                            item["target_slot"]
                            for item in target_diagnostics
                            if item["target_id"] == principal_id
                        ),
                        None,
                    ),
                    "targets": target_diagnostics,
                    "risk_ranking": [item[0] for item in ranking],
                    "risk_margin_top1_top2": top_margin,
                    "risk_target_switch_count": risk_target_switches,
                    "maneuver_event": bool(
                        scenario.maneuver_step is not None
                        and step_index == scenario.maneuver_step
                    ),
                    "q": 0.0 if principal is None else principal.q,
                    "q_hat": 0.0 if principal is None else principal.q_hat,
                    "omega": 0.0 if principal is None else principal.omega,
                    "omega_hat": 0.0 if principal is None else principal.omega_hat,
                    "m_q": 0.0 if principal is None else principal.m_q,
                    "m_omega": 0.0 if principal is None else principal.m_omega,
                    "m": 0.0 if principal is None else principal.m,
                    "c": 0.0 if principal is None else principal.c,
                    "h": 0.0 if principal is None else principal.h,
                    "risk": risk.risk,
                    "alpha": risk.alpha,
                    "maximum_closing_rate": max(
                        (item.q for item in risk.targets), default=float("nan")
                    ),
                    "minimum_abs_los_rate": min(
                        (abs(item.omega) for item in risk.targets), default=float("nan")
                    ),
                    "predicted_minimum_distance": predicted_minimum,
                    "minimum_distance": min(
                        (target.distance for target in observation.targets),
                        default=float("nan"),
                    ),
                    "collision": False,
                    "success": False,
                    "collision_target_id": None,
                }
            )
            requested_actions.append(int(action))
            result = env.step(action)
            trace_steps[-1]["collision"] = bool(
                result.info.termination_reason == "collision"
            )
            trace_steps[-1]["success"] = bool(
                result.info.termination_reason == "goal"
            )
            trace_steps[-1]["applied_heading_command"] = float(
                result.info.action.applied_yaw_rate_command
            )
            trace_steps[-1]["applied_speed_command"] = float(
                result.info.action.applied_longitudinal_command
            )
            applied_yaw_commands.append(result.info.action.applied_yaw_rate_command)
            applied_speed_commands.append(result.info.action.applied_longitudinal_command)
            if result.info.termination_reason == "collision":
                collision_target_id = min(
                    env.targets,
                    key=lambda target: float(
                        np.linalg.norm(target.position - env.ownship.position)
                    ),
                ).target_id
                trace_steps[-1]["collision_target_id"] = collision_target_id
            observation = result.observation
            risk = tracker.evaluate(observation)
            state = self.vectorizer.encode(observation)
            reward += result.navigation_reward - float(
                self.config["reward_safety_cost_scale"]
            ) * result.actual_safety_cost
            position = np.asarray(observation.ownship[:2], dtype=np.float64)
            path_length += float(np.linalg.norm(position - previous_position))
            previous_position = position
            current_distance = min(
                (target.distance for target in observation.targets), default=float("nan")
            )
            if np.isfinite(current_distance):
                minimum_distance = (
                    min(minimum_distance, current_distance)
                    if np.isfinite(minimum_distance)
                    else current_distance
                )
            command = (
                result.info.action.applied_longitudinal_command,
                result.info.action.applied_yaw_rate_command,
            )
            if not np.allclose(command, previous_command, atol=1e-8):
                switches += 1
            previous_command = command
            cumulative_turn += abs(command[1]) * env.dt * env.substeps
            cumulative_speed_change += abs(
                result.info.action.applied_longitudinal_command
                - result.info.action.previous_longitudinal_command
            )
            intrusion_steps += int(result.info.safety.ship_domain_intrusion > 0.0)
            colregs_violations += int(result.info.colregs_violation_score > 0.5)
            emergency_deviations += int(
                result.info.action.emergency_interruption
                and result.info.colregs_violation_score > 0.5
            )
            termination = result.info.termination_reason
            if result.terminated or result.truncated:
                break

        maneuver_step = scenario.maneuver_step
        response = compute_response_time(
            trace_steps,
            maneuver_step,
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
        response_time = (
            float("nan")
            if response.first_action_response_time is None
            else response.first_action_response_time
        )
        response_success = (
            float("nan")
            if response.response_success is None
            else float(response.response_success)
        )
        effective_response_time = (
            float("nan")
            if response.effective_response_time is None
            else response.effective_response_time
        )
        post_distances = (
            [item["minimum_distance"] for item in trace_steps[maneuver_step:]]
            if maneuver_step is not None
            else [item["minimum_distance"] for item in trace_steps]
        )
        finite_post = [value for value in post_distances if np.isfinite(value)]
        first_maneuver = self._first_maneuver(trace_steps, maneuver_step)
        correct_initial = self._correct_initial_maneuver(
            scenario.scenario_id, first_maneuver
        )
        count = max(len(trace_steps), 1)
        reverse_switches = sum(
            1
            for left, right in zip(requested_actions, requested_actions[1:])
            if (left % 5 - 2) * (right % 5 - 2) < 0
        )

        def sign_flips(values: list[float]) -> int:
            signs = [int(np.sign(value)) for value in values if abs(value) > 1e-9]
            return sum(left != right for left, right in zip(signs, signs[1:]))

        heading_flips = sign_flips(applied_yaw_commands)
        speed_flips = sign_flips(applied_speed_commands)
        metrics = EpisodeMetrics(
            method=str(self.config["method"]),
            scenario=scenario.scenario_id,
            category=scenario.category,
            seed=int(seed),
            reward=float(reward),
            success=float(termination == "goal"),
            collision=float(termination == "collision"),
            timeout=float(termination == "time_limit"),
            minimum_distance=float(minimum_distance),
            safety_domain_intrusion_rate=intrusion_steps / count,
            safety_domain_intrusion_duration=intrusion_steps * env.dt * env.substeps,
            post_maneuver_collision=float(
                termination == "collision"
                and maneuver_step is not None
                and len(trace_steps) >= maneuver_step
            ),
            response_time=response_time,
            post_maneuver_minimum_distance=(min(finite_post) if finite_post else float("nan")),
            response_success=response_success,
            navigation_time=len(trace_steps) * env.dt * env.substeps,
            path_length=path_length,
            average_speed=float(np.mean([item["ownship_speed"] for item in trace_steps])),
            cumulative_turn=cumulative_turn,
            cumulative_speed_change=cumulative_speed_change,
            action_switch_count=switches,
            colregs_violation_rate=colregs_violations / count,
            correct_initial_maneuver=correct_initial,
            emergency_rule_deviation_rate=emergency_deviations / count,
            effective_response_time=effective_response_time,
            risk_target_switch_count=risk_target_switches,
            reverse_action_switch_count=reverse_switches,
            heading_command_sign_flips=heading_flips,
            speed_command_sign_flips=speed_flips,
            action_oscillation_rate=reverse_switches / max(count - 1, 1),
            collision_target_id=collision_target_id,
        )
        trace = {
            "method": self.config["method"],
            "scenario": scenario.scenario_id,
            "category": scenario.category,
            "seed": seed,
            "maneuver_step": maneuver_step,
            "scenario_seed": scenario.scenario_seed,
            "scenario_pattern": scenario.pattern,
            "scenario_mirror": scenario.mirror,
            "maneuver_steps": list(scenario.maneuver_steps),
            "risk_handoff_interval_steps": scenario.risk_handoff_interval_steps,
            "expected_risk_switch_count": scenario.expected_risk_switch_count,
            "goal": list(env.ownship.goal),
            "safety_radius": float(self.config["d_safe"]),
            "steps": trace_steps,
            "metrics": asdict(metrics),
            "response": asdict(response),
        }
        return metrics, trace

    @staticmethod
    def _first_maneuver(steps: list[dict[str, Any]], event: int | None) -> int | None:
        start = 0 if event is None else min(event, len(steps))
        baseline = steps[start - 1]["action"] if start > 0 else 7
        for item in steps[start:]:
            if item["action"] != baseline:
                return int(item["action"])
        return None

    @staticmethod
    def _correct_initial_maneuver(scenario_id: str, action: int | None) -> float:
        if action is None:
            return float("nan")
        # In the configured 3x5 grid, yaw indices 3/4 within each speed block are starboard.
        yaw_slot = action % 5
        if "head_on" in scenario_id or "crossing" in scenario_id:
            return float(yaw_slot in {3, 4})
        return float("nan")

    def aligned_history_evidence(self) -> dict[str, Any]:
        """Compare equal current states after stable versus just-changed histories."""

        stable = TMIRiskTracker(self.config)
        sudden = TMIRiskTracker(self.config)

        def obs(velocity: tuple[float, float]) -> SceneObservation:
            target = TargetObservation(
                "aligned_target", (10.0, 0.0), velocity, 10.0, 0.0, 3.141592653589793,
                float(np.linalg.norm(velocity)),
            )
            return SceneObservation(
                (5.0, 25.0, 0.0, 1.0, 0.0, 0.0),
                (40.0, 0.0, 40.0, 0.0),
                (0.0, 0.0), (), (target,), (), (), (),
            )

        current = obs((-1.0, 0.0))
        for _ in range(8):
            stable.evaluate(current)
            sudden.evaluate(obs((-0.2, 0.0)))
        stable_result = stable.evaluate(current, commit=False)
        sudden_result = sudden.evaluate(current, commit=False)
        state = self.vectorizer.encode(current)
        _, stable_values = self.agent.select_action(state, stable_result.alpha, 0.0)
        stable_action = int(np.argmax(stable_values))
        _, sudden_values = self.agent.select_action(state, sudden_result.alpha, 0.0)
        sudden_action = int(np.argmax(sudden_values))

        def record(label: str, result, values, action):
            target = result.targets[0]
            return {
                "history": label,
                "relative_position": list(current.targets[0].relative_position),
                "relative_velocity": list(current.targets[0].relative_velocity),
                "distance": target.distance,
                "q": target.q,
                "omega": target.omega,
                "m_q": target.m_q,
                "m_omega": target.m_omega,
                "m": target.m,
                "c": target.c,
                "h": target.h,
                "R": target.risk,
                "alpha": result.alpha,
                "action_q_values": [float(value) for value in values],
                "action": action,
            }

        return {
            "same_current_state": True,
            "stable": record("long_term_stable", stable_result, stable_values, stable_action),
            "sudden": record("just_changed", sudden_result, sudden_values, sudden_action),
            "note": "Post-change minimum distance and response time require a rollout and are reported by sudden scenario evaluations.",
        }


def _summary(values: list[float]) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95": float("nan")}
    std = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
    return {
        "mean": float(finite.mean()),
        "std": std,
        "ci95": 1.96 * std / math.sqrt(finite.size),
    }


def evaluate_suite(
    checkpoint: str | Path,
    scenarios: tuple[ScenarioDefinition, ...],
    episodes: int,
    output: str | Path,
    save_plots: bool = False,
    save_video: bool = False,
    language: str = "en",
    gate_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a suite with progress feedback and persist JSON/CSV/Markdown reports."""

    if episodes <= 0:
        raise ValueError("episodes must be positive")
    evaluator = ScenarioEvaluator(checkpoint, gate_config=gate_config)
    destination = Path(output).resolve()
    reports = destination / "reports"
    trajectories = destination / "trajectories"
    plots = destination / "plots"
    videos = destination / "videos"
    for directory in (reports, trajectories, plots, videos):
        directory.mkdir(parents=True, exist_ok=True)
    rows: list[EpisodeMetrics] = []
    progress = tqdm(total=len(scenarios) * episodes, desc="Evaluation", unit="ep", dynamic_ncols=True)
    try:
        for scenario in scenarios:
            for episode_index in range(episodes):
                seed = int(evaluator.config["seed"]) + episode_index
                realized = materialize_scenario(scenario, seed, evaluator.config)
                metrics, trace = evaluator.run_episode(realized, seed)
                rows.append(metrics)
                trace_path = trajectories / f"{scenario.scenario_id}_seed{seed}.json"
                trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
                if save_plots and episode_index == 0:
                    plot_trajectory(trace, plots / f"{scenario.scenario_id}_trajectory", language)
                    if scenario.maneuver_step is not None:
                        plot_tmi_mechanism(trace, plots / f"{scenario.scenario_id}_tmi", language)
                if save_video and episode_index == 0:
                    save_animation(trace, videos / scenario.scenario_id, language)
                subset = rows[-episodes:]
                progress.update(1)
                progress.set_postfix(
                    scenario=scenario.scenario_id,
                    method=evaluator.config["method"],
                    seed=seed,
                    episode=f"{episode_index + 1}/{episodes}",
                    success=int(sum(item.success for item in subset)),
                    collision=int(sum(item.collision for item in subset)),
                    timeout=int(sum(item.timeout for item in subset)),
                    success_rate=f"{np.mean([item.success for item in subset]):.2f}",
                    collision_rate=f"{np.mean([item.collision for item in subset]):.2f}",
                    min_distance=f"{np.nanmean([item.minimum_distance for item in subset]):.2f}",
                    path=f"{np.mean([item.path_length for item in subset]):.2f}",
                )
    finally:
        progress.close()

    metric_names = [
        name for name in EpisodeMetrics.__dataclass_fields__
        if name not in {"method", "scenario", "category", "seed", "collision_target_id"}
    ]
    aggregates: list[dict[str, Any]] = []
    for scenario in scenarios:
        subset = [item for item in rows if item.scenario == scenario.scenario_id]
        aggregate: dict[str, Any] = {
            "method": evaluator.config["method"],
            "scenario": scenario.scenario_id,
            "category": scenario.category,
            "episodes": len(subset),
            "seeds": sorted({item.seed for item in subset}),
            "success_count": int(sum(item.success for item in subset)),
            "collision_count": int(sum(item.collision for item in subset)),
            "timeout_count": int(sum(item.timeout for item in subset)),
        }
        for name in metric_names:
            statistics = _summary([float(getattr(item, name)) for item in subset])
            for statistic, value in statistics.items():
                aggregate[f"{name}_{statistic}"] = value
        aggregates.append(aggregate)

    evidence = evaluator.aligned_history_evidence()
    result = {
        "checkpoint": str(Path(checkpoint).resolve()),
        "method": evaluator.config["method"],
        "episodes_per_scenario": episodes,
        "per_episode": [asdict(item) for item in rows],
        "aggregates": aggregates,
        "aligned_history_evidence": evidence,
        "collision_target_counts": dict(
            Counter(
                item.collision_target_id
                for item in rows
                if item.collision_target_id is not None
            )
        ),
    }
    (reports / "test_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=True), encoding="utf-8"
    )
    fields = sorted({key for row in aggregates for key in row})
    with (reports / "test_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(aggregates)
    lines = [
        "# TMI-IQN test summary",
        "",
        f"Checkpoint: `{Path(checkpoint).resolve()}`",
        "",
        "| Scenario | Episodes | Success | Collision | Min distance mean | Response mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['scenario']} | {row['episodes']} | {row['success_count']} | "
            f"{row['collision_count']} | {row['minimum_distance_mean']:.3f} | "
            f"{row['response_time_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The report contains smoke/evaluation measurements only; it does not claim converged policy performance.",
        ]
    )
    (reports / "test_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (reports / "aligned_history_evidence.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )
    return result
