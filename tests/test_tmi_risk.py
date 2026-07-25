from __future__ import annotations

from pathlib import Path

import numpy as np

from acbr_siqn.environment.contracts import SceneObservation, TargetObservation
from tmi_iqn.config import load_config
from tmi_iqn.risk import TMIRiskTracker


ROOT = Path(__file__).resolve().parents[1]


def observation(targets: list[tuple[str, tuple[float, float], tuple[float, float]]]):
    return SceneObservation(
        ownship=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        goal_relative=(20.0, 0.0, 20.0, 0.0),
        current_disturbance=(0.0, 0.0),
        static_obstacles=(),
        targets=tuple(
            TargetObservation(
                target_id=target_id,
                relative_position=position,
                relative_velocity=velocity,
                distance=float(np.linalg.norm(position)),
                bearing=float(np.arctan2(position[1], position[0])),
                heading_difference=0.0,
                speed=float(np.linalg.norm(velocity)),
            )
            for target_id, position, velocity in targets
        ),
        target_history=(),
        encounters=(),
        belief_summaries=(),
    )


def tracker(**overrides) -> TMIRiskTracker:
    config = load_config(ROOT / "configs" / "smoke_test.yaml")
    config.update(overrides)
    return TMIRiskTracker(config)


def test_first_observation_has_zero_innovation_and_uses_current_threat():
    risk = tracker().evaluate(observation([("a", (10.0, 0.0), (-1.0, 0.0))]))
    assert risk.targets[0].first_observation
    assert risk.targets[0].m == 0.0
    assert risk.targets[0].c > 0.0


def test_sudden_acceleration_toward_ownship_increases_innovation_and_risk():
    model = tracker()
    base = model.evaluate(observation([("a", (10.0, 0.0), (-1.0, 0.0))]))
    sudden = model.evaluate(observation([("a", (9.5, 0.0), (-2.0, 0.0))]))
    assert sudden.targets[0].m_q > 0.0
    assert sudden.targets[0].m > base.targets[0].m
    assert sudden.targets[0].risk > sudden.targets[0].c


def test_sudden_turn_toward_is_higher_than_turn_away():
    toward = tracker()
    away = tracker()
    initial = observation([("a", (10.0, 0.0), (0.0, 1.0))])
    toward.evaluate(initial)
    away.evaluate(initial)
    toward_risk = toward.evaluate(
        observation([("a", (10.0, 0.0), (-1.0, 0.0))])
    )
    away_risk = away.evaluate(
        observation([("a", (10.0, 0.0), (1.0, 0.0))])
    )
    assert toward_risk.targets[0].m > away_risk.targets[0].m
    assert away_risk.targets[0].risk == 0.0


def test_stable_motion_innovation_decays_as_ema_catches_up():
    model = tracker(rho=0.5)
    model.evaluate(observation([("a", (10.0, 0.0), (-0.5, 0.0))]))
    values = []
    for position in (9.5, 9.0, 8.5, 8.0):
        result = model.evaluate(observation([("a", (position, 0.0), (-1.5, 0.0))]))
        values.append(result.targets[0].m)
    assert all(left > right for left, right in zip(values, values[1:]))


def test_far_and_departing_targets_have_zero_risk():
    model = tracker()
    far = model.evaluate(observation([("far", (30.0, 0.0), (-3.0, 0.0))]))
    model.reset()
    departing = model.evaluate(observation([("away", (10.0, 0.0), (1.0, 0.0))]))
    assert far.risk == 0.0
    assert departing.risk == 0.0


def test_target_reordering_never_swaps_ema_history():
    model = tracker(rho=0.8)
    model.evaluate(
        observation(
            [
                ("slow", (10.0, 0.0), (-0.5, 0.0)),
                ("fast", (12.0, 0.0), (-2.0, 0.0)),
            ]
        )
    )
    result = model.evaluate(
        observation(
            [
                ("fast", (11.0, 0.0), (-2.0, 0.0)),
                ("slow", (9.5, 0.0), (-0.5, 0.0)),
            ]
        )
    )
    by_id = {item.target_id: item for item in result.targets}
    assert abs(by_id["fast"].q - by_id["fast"].q_hat) < 1e-6
    assert abs(by_id["slow"].q - by_id["slow"].q_hat) < 1e-6


def test_disappear_and_reappear_resets_history():
    model = tracker()
    model.evaluate(observation([("a", (10.0, 0.0), (-1.0, 0.0))]))
    model.evaluate(observation([]))
    result = model.evaluate(observation([("a", (9.0, 0.0), (-3.0, 0.0))]))
    assert result.targets[0].first_observation
    assert result.targets[0].m == 0.0


def test_mathematical_ranges_hold_for_random_finite_inputs():
    rng = np.random.default_rng(7)
    model = tracker()
    for step in range(100):
        items = []
        for index in range(5):
            position = tuple(rng.uniform(-25.0, 25.0, size=2))
            velocity = tuple(rng.uniform(-3.0, 3.0, size=2))
            items.append((str(index), position, velocity))
        result = model.evaluate(observation(items))
        assert model.alpha_min <= result.alpha <= 1.0
        assert 0.0 <= result.risk <= 1.0
        for item in result.targets:
            assert 0.0 <= item.m <= 1.0
            assert 0.0 <= item.c <= 1.0
            assert 0.0 <= item.h <= 1.0
            assert 0.0 <= item.risk <= 1.0
