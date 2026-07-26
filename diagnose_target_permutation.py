"""Audit whether frozen policies depend on non-physical target slot order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tmi_iqn.permutation_audit import audit_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--episodes-per-family", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=610000)
    parser.add_argument("--cpu-threads", type=int, default=3)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.cpu_threads)
    report = audit_checkpoints(
        arguments.checkpoints,
        episodes_per_family=arguments.episodes_per_family,
        seed_start=arguments.seed_start,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
