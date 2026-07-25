from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from visualization.paper_figures import figure4_risk_matrix
from visualization.trace_schema import EpisodeTrace, StepTrace


def test_figure4_requires_and_preserves_fifteen_action_positions() -> None:
    trace = EpisodeTrace(seed=1)
    trace.append(StepTrace(
        timestamp=0.0, episode_step=0,
        risk={"short_term_cvar": list(range(15)), "long_term_cvar": list(range(15)),
              "collision_probability": [0.0] * 15,
              "short_safe_mask": [True] * 15, "long_safe_mask": [True] * 15,
              "combined_safe_mask": [True] * 15, "selected_action": 7},
    ))
    figure = figure4_risk_matrix(trace)
    assert len(figure.axes[0].get_xticks()) == 15
    figure.clf()
