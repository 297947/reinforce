"""Measure the TMI-IQN CPU pipeline using a bounded reproducible workload."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.benchmark import benchmark_cpu
from tmi_iqn.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cpu_fast.yaml"))
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = benchmark_cpu(load_config(arguments.config), arguments.repetitions)
    text = json.dumps(result, indent=2)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
