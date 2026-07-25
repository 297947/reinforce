"""Zero-learning policy audit for training-environment admission."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from tmi_iqn.config import make_environment_config
from tmi_iqn.environment import TMIEnv
from tmi_iqn.model import ReturnIQN
from tmi_iqn.observation import SceneVectorizer
from tmi_iqn.training_scenarios import TrainingScenarioGenerator, apply_training_scenario


@dataclass(frozen=True)
class PolicyAuditMetrics:
    policy: str
    episodes: int
    success_rate: float
    collision_rate: float
    timeout_rate: float
    goal_reach_rate: float
    minimum_distance: float
    safety_domain_intrusion_rate: float
    path_length: float
    by_scenario_family: dict[str, dict[str, float]]


def _direct_action(observation) -> int:
    bearing = float(observation.goal_relative[3])
    if bearing > 0.35:
        return 10
    if bearing > 0.08:
        return 11
    if bearing < -0.35:
        return 14
    if bearing < -0.08:
        return 13
    return 12


def _reactive_action(observation) -> int:
    threats = [
        target
        for target in observation.targets
        if target.distance < 12.0 and abs(target.bearing) < 0.9
    ]
    if threats:
        # COLREGs-compatible starboard maneuver while retaining propulsion.
        return 14
    return _direct_action(observation)


def _run_policy(
    name: str,
    episodes: int,
    config: dict[str, Any],
    policy: Callable[[Any, np.ndarray], int],
    seed: int,
) -> PolicyAuditMetrics:
    base = make_environment_config(config)
    generator = TrainingScenarioGenerator(config, seed + 11)
    vectorizer = SceneVectorizer(config)
    successes = collisions = timeouts = 0
    minimum_distances: list[float] = []
    intrusion_rates: list[float] = []
    path_lengths: list[float] = []
    family_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    for episode in range(episodes):
        global_step = int(
            episode * int(config["max_environment_steps"]) / max(episodes, 1)
        )
        scenario = generator.sample(global_step)
        env = TMIEnv(apply_training_scenario(base, scenario), seed=seed + episode)
        observation, _ = env.reset(seed=seed + episode)
        previous = np.asarray(observation.ownship[:2], dtype=np.float64)
        minimum = min((item.distance for item in observation.targets), default=float("inf"))
        path = 0.0
        intrusions = 0
        steps = 0
        result = None
        while True:
            state = vectorizer.encode(observation)
            action = int(policy(observation, state))
            result = env.step(action)
            observation = result.observation
            current = np.asarray(observation.ownship[:2], dtype=np.float64)
            path += float(np.linalg.norm(current - previous))
            previous = current
            minimum = min(
                minimum,
                min((item.distance for item in observation.targets), default=float("inf")),
            )
            intrusions += int(result.info.safety.ship_domain_intrusion > 0.0)
            steps += 1
            if result.terminated or result.truncated:
                break
        reason = result.info.termination_reason
        success = reason == "goal" and reason != "collision" and reason != "time_limit"
        collision = reason == "collision"
        timeout = reason == "time_limit"
        if int(success) + int(collision) + int(timeout) != 1:
            raise AssertionError("episode outcome must be exactly one of success/collision/timeout")
        successes += int(success)
        collisions += int(collision)
        timeouts += int(timeout)
        minimum_distances.append(minimum)
        intrusion_rates.append(intrusions / max(steps, 1))
        path_lengths.append(path)
        family_rows[scenario.metadata.scenario_family].append(
            {
                "success": float(success),
                "collision": float(collision),
                "timeout": float(timeout),
                "minimum_distance": float(minimum),
                "intrusion_rate": intrusions / max(steps, 1),
                "path_length": path,
            }
        )
    by_family = {
        family: {
            "episodes": float(len(rows)),
            "success_rate": float(np.mean([row["success"] for row in rows])),
            "collision_rate": float(np.mean([row["collision"] for row in rows])),
            "timeout_rate": float(np.mean([row["timeout"] for row in rows])),
            "minimum_distance": float(
                np.mean([row["minimum_distance"] for row in rows])
            ),
            "safety_domain_intrusion_rate": float(
                np.mean([row["intrusion_rate"] for row in rows])
            ),
            "path_length": float(np.mean([row["path_length"] for row in rows])),
        }
        for family, rows in sorted(family_rows.items())
    }
    return PolicyAuditMetrics(
        policy=name,
        episodes=episodes,
        success_rate=successes / episodes,
        collision_rate=collisions / episodes,
        timeout_rate=timeouts / episodes,
        goal_reach_rate=successes / episodes,
        minimum_distance=float(np.mean(minimum_distances)),
        safety_domain_intrusion_rate=float(np.mean(intrusion_rates)),
        path_length=float(np.mean(path_lengths)),
        by_scenario_family=by_family,
    )


def run_zero_learning_audit(
    config: dict[str, Any], output_directory: str | Path
) -> dict[str, Any]:
    """Measure untrained/reference policies on the identical scenario stream."""

    settings = config["zero_learning_audit"]
    seed = int(config["seed"]) + 50000
    rng = np.random.default_rng(seed)
    vectorizer = SceneVectorizer(config)
    prototype = TMIEnv(make_environment_config(config), seed=seed)
    torch.manual_seed(seed)
    random_network = ReturnIQN(
        vectorizer.state_dimension,
        prototype.action_size,
        int(config["hidden_dimension"]),
        int(config["cosine_embedding_dimension"]),
        int(config["num_quantiles_action"]),
    ).eval()

    def random_policy(_observation, _state):
        return int(rng.integers(prototype.action_size))

    def random_network_policy(_observation, state):
        with torch.inference_mode():
            values, _ = random_network.action_values(
                torch.from_numpy(state).reshape(1, -1),
                torch.ones(1),
                int(config["num_quantiles_action"]),
            )
        return int(values.argmax(dim=1)[0])

    specifications = (
        ("random", int(settings["random_episodes"]), random_policy),
        ("direct_to_goal", int(settings["direct_to_goal_episodes"]), lambda obs, _: _direct_action(obs)),
        ("hold_course", int(settings["hold_course_episodes"]), lambda _obs, _state: 12),
        ("random_network", int(settings["random_network_episodes"]), random_network_policy),
        ("reactive_baseline", int(settings["baseline_model_episodes"]), lambda obs, _: _reactive_action(obs)),
    )
    results = [
        _run_policy(name, episodes, config, policy, seed)
        for name, episodes, policy in specifications
    ]
    by_name = {item.policy: item for item in results}
    admitted = bool(
        by_name["random"].success_rate <= float(settings["random_success_ceiling"])
        and by_name["direct_to_goal"].success_rate
        <= float(settings["direct_success_ceiling"])
        and by_name["hold_course"].success_rate
        <= float(settings["hold_success_ceiling"])
    )
    report = {
        "seed": seed,
        "policies": [asdict(item) for item in results],
        "admission_thresholds_passed": admitted,
        "success_definition": "goal reached AND not collided AND not timed out",
    }
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    (output / "zero_learning_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = ["# Zero-learning environment audit", ""]
    for item in results:
        lines.append(
            f"- {item.policy}: success={item.success_rate:.4f}, "
            f"collision={item.collision_rate:.4f}, timeout={item.timeout_rate:.4f}, "
            f"mean minimum distance={item.minimum_distance:.3f}"
        )
    lines.extend(("", f"Admission thresholds passed: **{admitted}**"))
    (output / "zero_learning_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report
