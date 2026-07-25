"""Run the equal-budget 100k TMI/LOS/speed-magnitude gate sequentially."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tmi_iqn.config import load_config
from tmi_iqn.experiment import TMIExperiment


CONFIGS = (
    Path("configs/gate_100k.yaml"),
    Path("configs/gate_100k_los.yaml"),
    Path("configs/gate_100k_speed_magnitude.yaml"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/gate_100k_v2"))
    arguments = parser.parse_args()
    results = []
    for path in CONFIGS:
        config = load_config(path)
        name = f"{config['method']}_{config['risk_variant']}_seed{config['seed']}"
        result = TMIExperiment(config, run_directory=arguments.output / name).train()
        results.append({"config": str(path), **result})
        if result["status"] != "completed" or result["global_step"] != 100000:
            raise RuntimeError(f"gate run failed its exact budget: {name}")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
