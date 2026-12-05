"""Locate artifacts in the clone or in COLAB_ARTIFACT_ROOT and verify SHA-256."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from shared.repo import handoff_root, repo_root

CHECKPOINT_ID = "checkpoint-250"
BASE_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTER_SHA256 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
ADAPTER_RELATIVE = Path(
    "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
)
INFERENCE_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "README.md",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict:
    path = handoff_root() / "ARTIFACT_MANIFEST.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _search_roots() -> list[Path]:
    roots = [repo_root()]
    override = os.environ.get("COLAB_ARTIFACT_ROOT", "").strip()
    if override:
        roots.append(Path(override).expanduser())
    return roots


def resolve_repo_path(relative: str) -> Path:
    """Return the first existing copy of a repository-relative path."""
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise ValueError("Artifact paths must be relative to the repository or COLAB_ARTIFACT_ROOT.")
    checked: list[str] = []
    for root in _search_roots():
        candidate = root / relative_path
        checked.append(str(candidate))
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{relative} was not found. Checked: {checked}. "
        "Set COLAB_ARTIFACT_ROOT to the directory that contains the same relative path."
    )


def verify_sha256(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def checkpoint_dir() -> Path:
    found = resolve_repo_path(ADAPTER_RELATIVE.as_posix())
    if not found.is_dir():
        raise FileNotFoundError(f"Checkpoint 250 path is not a directory: {found}")
    weights = found / "adapter_model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(
            "adapter_model.safetensors is missing. The file is gitignored (*.safetensors). "
            "Copy the inference bundle into COLAB_ARTIFACT_ROOT or the repository path. "
            "Do not substitute the October relabel adapter."
        )
    verify_sha256(weights, ADAPTER_SHA256)
    return found
