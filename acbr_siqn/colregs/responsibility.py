"""Ownship COLREGs responsibility assignment, separate from classification."""

from __future__ import annotations

from enum import Enum

from acbr_siqn.colregs.encounter_classifier import EncounterType


class OwnshipResponsibility(str, Enum):
    """Ownship's high-level responsibility in one canonical encounter."""

    NONE = "NONE"
    GIVE_WAY = "GIVE_WAY"
    STAND_ON = "STAND_ON"
    MUTUAL = "MUTUAL"


def assign_ownship_responsibility(
    encounter_type: EncounterType,
) -> OwnshipResponsibility:
    """Map classified geometry to a distinct responsibility state."""

    if encounter_type is EncounterType.CLEAR:
        return OwnshipResponsibility.NONE
    if encounter_type is EncounterType.HEAD_ON:
        return OwnshipResponsibility.MUTUAL
    if encounter_type in {
        EncounterType.STARBOARD_CROSSING,
        EncounterType.OVERTAKING,
    }:
        return OwnshipResponsibility.GIVE_WAY
    return OwnshipResponsibility.STAND_ON
