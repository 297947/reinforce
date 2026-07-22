"""Canonical COLREGs encounter classification for Phase 5."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class EncounterType(str, Enum):
    """Canonical geometric encounter types used by rule processing."""

    CLEAR = "CLEAR"
    HEAD_ON = "HEAD_ON"
    STARBOARD_CROSSING = "STARBOARD_CROSSING"
    PORT_CROSSING = "PORT_CROSSING"
    OVERTAKING = "OVERTAKING"


@dataclass(frozen=True)
class EncounterAssessment:
    """One target's classified geometry without compliance or belief state."""

    target_id: str
    encounter_type: EncounterType
    relative_bearing: float
    dcpa: float
    tcpa: float


class EncounterClassifier:
    """Classify risk encounters from ownship-body-frame geometry."""

    def __init__(self, config: dict[str, Any]):
        self.head_on_bearing = np.deg2rad(
            float(config["head_on_bearing_tolerance_degrees"])
        )
        self.head_on_heading = np.deg2rad(
            float(config["head_on_heading_tolerance_degrees"])
        )
        self.overtaking_heading = np.deg2rad(
            float(config["overtaking_heading_tolerance_degrees"])
        )
        self.risk_dcpa = float(config["risk_dcpa"])
        self.risk_tcpa = float(config["risk_tcpa"])

    def classify(
        self,
        target_id: str,
        relative_body_position: tuple[float, float],
        heading_difference: float,
        dcpa: float,
        tcpa: float,
    ) -> EncounterAssessment:
        """Return one canonical encounter from finite observable geometry."""

        position = np.asarray(relative_body_position, dtype=np.float64)
        values = (*position, heading_difference, dcpa, tcpa)
        if position.shape != (2,) or not np.isfinite(values).all():
            raise ValueError("encounter geometry must be finite")
        bearing = float(np.arctan2(position[1], position[0]))
        active_risk = 0.0 < tcpa <= self.risk_tcpa and dcpa <= self.risk_dcpa
        if not active_risk:
            encounter = EncounterType.CLEAR
        elif (
            position[0] > 0.0
            and abs(bearing) <= self.head_on_bearing
            and abs(abs(heading_difference) - np.pi) <= self.head_on_heading
        ):
            encounter = EncounterType.HEAD_ON
        elif (
            position[0] > 0.0
            and abs(heading_difference) <= self.overtaking_heading
        ):
            encounter = EncounterType.OVERTAKING
        elif position[1] < 0.0:
            encounter = EncounterType.STARBOARD_CROSSING
        else:
            encounter = EncounterType.PORT_CROSSING
        return EncounterAssessment(
            target_id=str(target_id),
            encounter_type=encounter,
            relative_bearing=bearing,
            dcpa=float(dcpa),
            tcpa=float(tcpa),
        )
