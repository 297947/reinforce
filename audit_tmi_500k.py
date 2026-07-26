"""Execute the frozen TMI-IQN 500k post-training audit in independent stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.posttrain_audit import (
    analyze_alpha_actions,
    analyze_convergence,
    audit_checkpoint,
    audit_run_files,
    reproduce_fixed_evaluation,
    run_fixed_environment_baselines,
    run_scenario_audits,
    write_metadata,
    generate_audit_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("static", "reload", "baselines", "scenarios", "alpha", "report"))
    parser.add_argument("--run", type=Path, default=Path("runs/formal_500k_tmi_seed2026"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/formal_500k_tmi_seed2026/checkpoints/last.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/audit_formal_500k_tmi_seed2026"))
    parser.add_argument("--episodes-per-scenario", type=int, default=300)
    parser.add_argument("--scenario-category", action="append")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    write_metadata(arguments.run, arguments.checkpoint, arguments.output)
    if arguments.stage == "static":
        result = {"files": audit_run_files(arguments.run, arguments.output), "convergence": analyze_convergence(arguments.run, arguments.output)}
    elif arguments.stage == "reload":
        result = {"checkpoint": audit_checkpoint(arguments.checkpoint, arguments.output), "evaluation": reproduce_fixed_evaluation(arguments.checkpoint, arguments.output)}
    elif arguments.stage == "baselines":
        result = run_fixed_environment_baselines(arguments.checkpoint, arguments.output)
    elif arguments.stage == "scenarios":
        result = run_scenario_audits(
            arguments.checkpoint,
            arguments.output,
            arguments.episodes_per_scenario,
            arguments.scenario_category,
        )
    elif arguments.stage == "alpha":
        result = analyze_alpha_actions(arguments.checkpoint, arguments.output)
    else:
        result = generate_audit_report(
            arguments.run,
            arguments.output,
            Path("docs/TMI_IQN_500K_POSTTRAIN_AUDIT.md"),
        )
    print(json.dumps({"stage": arguments.stage, "output": str(arguments.output.resolve()), "summary": result}, indent=2, ensure_ascii=False, allow_nan=True))


if __name__ == "__main__":
    main()
