"""TMI environment adapter with no CPA term in the learning reward path."""

from __future__ import annotations

import numpy as np

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.environment.contracts import SafetyCostBreakdown
from acbr_siqn.utils.validation import require_finite


class TMIEnv(ACBREnv):
    """Reuse single-ownship dynamics while excluding DCPA/TCPA safety costs."""

    def _safety_breakdown(self) -> SafetyCostBreakdown:
        collision_indicator = self._collision_indicator()
        minimum_domain_distance = np.inf
        for target in self.targets:
            minimum_domain_distance = min(
                minimum_domain_distance,
                self.actual_ship_domain.normalized_distance(
                    self.ownship.position,
                    target.position,
                    target.heading,
                ),
            )
        domain_severity = (
            max(1.0 - minimum_domain_distance, 0.0) ** 2
            if np.isfinite(minimum_domain_distance)
            else 0.0
        )
        weights = self.config["safety_cost"]
        breakdown = SafetyCostBreakdown(
            collision=float(weights["collision"]) * collision_indicator,
            ship_domain_intrusion=float(weights["ship_domain_intrusion"])
            * domain_severity,
            dangerous_cpa=0.0,
        )
        require_finite(
            "TMI actual safety cost",
            (breakdown.collision, breakdown.ship_domain_intrusion),
        )
        return breakdown
