"""Render an archived ACBR-SIQN trace without running an episode."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.episode_dashboard import build_dashboard
from visualization.paper_figures import (
    figure1_encounter, figure2_decision_snapshots, figure3_belief_evolution, figure4_risk_matrix,
    figure5_causal_chain,
)
from visualization.trace_schema import EpisodeTrace
from visualization.export_utils import export_figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    trace = EpisodeTrace.from_json(args.trace.read_text(encoding="utf-8"))
    figures = {
        "episode_dashboard": build_dashboard(trace),
        "figure_01_encounter": figure1_encounter(trace),
        "figure_02_decision_snapshots": figure2_decision_snapshots(trace),
        "figure_03_belief_evolution": figure3_belief_evolution(trace),
        "figure_05_causal_chain": figure5_causal_chain(trace),
    }
    if trace.steps and isinstance(trace.steps[-1].risk, dict) and len(trace.steps[-1].risk.get("short_term_cvar", [])) == 15:
        figures["figure_04_risk_matrix"] = figure4_risk_matrix(trace)
    for name, figure in figures.items():
        export_figure(figure, args.output_dir / name, seed=trace.seed, scenario_id=trace.scenario_id)
        figure.clf()


if __name__ == "__main__":
    main()
