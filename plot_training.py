"""Regenerate paper-ready training diagnostics from one persisted run."""

from __future__ import annotations

import argparse
from pathlib import Path

from tmi_iqn.plots import generate_training_plots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    arguments = parser.parse_args()
    for path in generate_training_plots(arguments.run):
        print(path)


if __name__ == "__main__":
    main()
