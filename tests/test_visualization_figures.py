from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from visualization.paper_figures import figure1_encounter, figure2_decision_snapshots, figure3_belief_evolution, figure5_causal_chain
from visualization.trace_schema import EpisodeTrace, StepTrace


def _trace() -> EpisodeTrace:
    trace = EpisodeTrace(seed=1, scenario_id="test")
    trace.append(StepTrace(timestamp=0.0, episode_step=0,
        ownship={"state": [0.0, 0.0]}, targets=(), target_histories=(),
        belief=[{"mode_probabilities": {"CV": 0.7, "UNKNOWN": 0.3}, "switch_probability": 0.1}],
        prediction={"available": True}, risk={"combined_safe_mask": [True] * 15}, action=2))
    return trace


def test_paper_figures_render_from_trace() -> None:
    trace = _trace()
    for figure in (figure1_encounter(trace), figure2_decision_snapshots(trace), figure3_belief_evolution(trace), figure5_causal_chain(trace)):
        assert len(figure.axes) >= 1
        figure.clf()
