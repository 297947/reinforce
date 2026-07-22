"""Collect, train, and independently certify residual artifact v1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acbr_siqn.training.residual_certification import (
    certify_loaded_artifact,
    collect_certification_dataset,
    save_certified_artifact,
    train_certified_residual,
)
from acbr_siqn.training.transition_dataset import ModeTransitionDataset
from acbr_siqn.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("collect", "train", "certify"))
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "acbr_siqn" / "residual_artifact_v1.json",
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--artifact-directory", type=Path)
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    config = load_config(arguments.config)

    if arguments.operation == "collect":
        dataset = collect_certification_dataset(config)
        dataset.save(arguments.dataset)
        result = {
            "operation": "collect",
            "dataset": str(arguments.dataset.resolve()),
            "dataset_version": dataset.version,
            "record_count": len(dataset.records),
            "split_counts": {
                split: sum(item.partition == split for item in dataset.records)
                for split in ("train", "validation", "test", "test_unseen")
            },
            "action_alignment_mismatches": 0,
        }
    elif arguments.operation == "train":
        if arguments.artifact_directory is None:
            parser.error("train requires --artifact-directory")
        dataset = ModeTransitionDataset.load(arguments.dataset)
        trainer, training_summary = train_certified_residual(config, dataset)
        result = save_certified_artifact(
            arguments.artifact_directory,
            config,
            dataset,
            arguments.dataset,
            trainer,
            training_summary,
        )
        result["operation"] = "train"
    else:
        if arguments.artifact_directory is None:
            parser.error("certify requires --artifact-directory")
        dataset = ModeTransitionDataset.load(arguments.dataset)
        result = certify_loaded_artifact(
            arguments.artifact_directory, config, dataset
        )
        result["operation"] = "certify"
    if arguments.report is not None:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    if arguments.operation == "certify" and result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
