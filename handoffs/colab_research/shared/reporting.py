"""Shared experiment record for the ten Colab methods."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from shared.repo import repo_root

REQUIRED_FIELDS = (
    "experiment_id",
    "method_id",
    "git_commit",
    "git_dirty",
    "paper",
    "implementation_fidelity",
    "model_name",
    "model_revision",
    "adapter_sha256",
    "dataset_version",
    "split_hashes",
    "configuration",
    "seed",
    "hardware",
    "runtime_environment",
    "training",
    "generation",
    "raw_outputs",
    "aggregate_metrics",
    "runtime",
    "errors",
    "limitations",
    "status",
)


def git_identity() -> dict:
    root = repo_root()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"git_commit": None, "git_dirty": None, "git_error": str(exc)}
    return {"git_commit": commit, "git_dirty": dirty}


def new_record(method_id: str, experiment_id: str) -> dict:
    identity = git_identity()
    record = {
        "schema": "colab-research-result.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "method_id": method_id,
        "git_commit": identity.get("git_commit"),
        "git_dirty": identity.get("git_dirty"),
        "paper": None,
        "implementation_fidelity": "not_a_reproduction",
        "model_name": None,
        "model_revision": None,
        "adapter_sha256": None,
        "dataset_version": None,
        "split_hashes": {},
        "configuration": {},
        "seed": None,
        "hardware": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "runtime_environment": {"colab": False, "gpu_verified": False},
        "training": None,
        "generation": None,
        "raw_outputs": [],
        "aggregate_metrics": None,
        "runtime": {},
        "errors": [],
        "limitations": [],
        "status": "not_started",
    }
    if identity.get("git_error"):
        record["errors"].append(identity["git_error"])
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise RuntimeError(f"record is missing fields: {missing}")
    return record


def write_record(record: dict, directory: Path) -> Path:
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise ValueError(f"record is missing fields: {missing}")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "result.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = directory / "SUMMARY.md"
    summary.write_text(_summary(record), encoding="utf-8")
    return path


def _summary(record: dict) -> str:
    return "\n".join(
        [
            f"# {record['experiment_id']}",
            "",
            f"- Method: `{record['method_id']}`",
            f"- Status: `{record['status']}`",
            f"- Fidelity: `{record['implementation_fidelity']}`",
            f"- Adapter SHA-256: `{record['adapter_sha256']}`",
            f"- Metrics: `{record['aggregate_metrics']}`",
            "",
            "This file is a status record. A null metric is not a score.",
            "",
        ]
    )
