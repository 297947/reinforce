"""Reproducibility metadata and multi-format figure export."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_commit(cwd: str | Path = ".") -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "not_available"


def export_figure(fig: Any, output_stem: str | Path, *, config: Any = None,
                  seed: int | None = None, scenario_id: str = "not_available",
                  figure_generator_version: str = "1",
                  manifest_hash: str = "not_available",
                  residual_artifact_hash: str = "not_available") -> dict[str, Path]:
    """Export PDF/SVG/PNG and a sidecar manifest without changing figure data."""
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {suffix: stem.with_suffix(suffix) for suffix in (".pdf", ".svg", ".png")}
    fig.savefig(paths[".pdf"])
    fig.savefig(paths[".svg"])
    fig.savefig(paths[".png"], dpi=600)
    metadata = {"git_commit": git_commit(stem.parent), "config_hash": sha256_json(config) if config is not None else "not_available",
                "manifest_hash": manifest_hash, "residual_artifact_hash": residual_artifact_hash,
                "seed": seed if seed is not None else "not_available", "scenario_id": scenario_id,
                "figure_generator_version": figure_generator_version}
    metadata_path = stem.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    paths[".metadata.json"] = metadata_path
    return paths
