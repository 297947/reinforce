from __future__ import annotations

import numpy as np

from acbr_siqn.risk.short_term_risk import RiskGeometryDiagnostics


def test_geometry_diagnostics_are_copies_not_formal_arrays() -> None:
    source = np.zeros((4, 2))
    diagnostics = RiskGeometryDiagnostics(np.array(source, copy=True), {"t": np.array(source, copy=True)})
    source[0, 0] = 10.0
    assert diagnostics.ownship_positions[0, 0] == 0.0
