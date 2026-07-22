"""Canonical Phase 5 COLREGs classification and responsibility tests."""

from __future__ import annotations

import numpy as np

from acbr_siqn.colregs.encounter_classifier import (
    EncounterClassifier,
    EncounterType,
)
from acbr_siqn.colregs.responsibility import (
    OwnshipResponsibility,
    assign_ownship_responsibility,
)
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE5_CONFIG


def _classifier() -> EncounterClassifier:
    return EncounterClassifier(load_config(PHASE5_CONFIG)["colregs"])


def test_canonical_head_on_and_overtaking_classification() -> None:
    classifier = _classifier()
    head_on = classifier.classify("t", (10.0, 0.0), np.pi, 1.0, 5.0)
    overtaking = classifier.classify("t", (10.0, 0.0), 0.0, 1.0, 5.0)
    assert head_on.encounter_type is EncounterType.HEAD_ON
    assert overtaking.encounter_type is EncounterType.OVERTAKING
    assert assign_ownship_responsibility(
        head_on.encounter_type
    ) is OwnshipResponsibility.MUTUAL
    assert assign_ownship_responsibility(
        overtaking.encounter_type
    ) is OwnshipResponsibility.GIVE_WAY


def test_canonical_starboard_and_port_crossing_responsibilities() -> None:
    classifier = _classifier()
    starboard = classifier.classify("s", (8.0, -5.0), np.pi / 2.0, 1.0, 5.0)
    port = classifier.classify("p", (8.0, 5.0), -np.pi / 2.0, 1.0, 5.0)
    assert starboard.encounter_type is EncounterType.STARBOARD_CROSSING
    assert port.encounter_type is EncounterType.PORT_CROSSING
    assert assign_ownship_responsibility(
        starboard.encounter_type
    ) is OwnshipResponsibility.GIVE_WAY
    assert assign_ownship_responsibility(
        port.encounter_type
    ) is OwnshipResponsibility.STAND_ON


def test_non_threatening_geometry_is_clear() -> None:
    assessment = _classifier().classify("clear", (5.0, -2.0), 1.0, 8.0, -1.0)
    assert assessment.encounter_type is EncounterType.CLEAR
    assert assign_ownship_responsibility(
        assessment.encounter_type
    ) is OwnshipResponsibility.NONE
