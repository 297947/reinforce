"""Asymmetric ship-domain, hull-collision, and static-cost boundary tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.risk.ship_domain import (
    AsymmetricShipDomain,
    hull_collision_indicator,
    static_obstacle_cost,
)


def test_ship_domain_cost_is_zero_outside_each_asymmetric_radius() -> None:
    domain = AsymmetricShipDomain(fore=6.0, aft=3.0, port=4.0, starboard=5.0)
    target = np.zeros(2)
    assert domain.intrusion_severity(np.array([6.1, 0.0]), target, 0.0) == 0.0
    assert domain.intrusion_severity(np.array([-3.1, 0.0]), target, 0.0) == 0.0
    assert domain.intrusion_severity(np.array([0.0, 4.1]), target, 0.0) == 0.0
    assert domain.intrusion_severity(np.array([0.0, -5.1]), target, 0.0) == 0.0
    assert domain.intrusion_severity(np.array([5.0, 0.0]), target, 0.0) > 0.0
    assert domain.intrusion_severity(np.array([-2.0, 0.0]), target, 0.0) > 0.0


def test_hull_overlap_is_positive_and_separated_hulls_are_zero() -> None:
    assert hull_collision_indicator(
        np.array([0.0, 0.0]), 0.8, np.array([1.0, 0.0]), 0.8
    ) == 1.0
    assert hull_collision_indicator(
        np.array([0.0, 0.0]), 0.8, np.array([2.0, 0.0]), 0.8
    ) == 0.0


def test_static_obstacle_cost_is_exactly_zero_outside_safety_distance() -> None:
    outside = static_obstacle_cost(
        np.array([0.0, 0.0]),
        ownship_radius=0.8,
        obstacle_position=np.array([3.31, 0.0]),
        obstacle_radius=1.0,
        safety_distance=1.5,
    )
    inside = static_obstacle_cost(
        np.array([0.0, 0.0]),
        ownship_radius=0.8,
        obstacle_position=np.array([2.0, 0.0]),
        obstacle_radius=1.0,
        safety_distance=1.5,
    )
    assert outside == 0.0
    assert inside > 0.0
