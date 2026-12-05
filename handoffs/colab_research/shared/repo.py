"""Repository root discovery without a workstation path."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Walk upward from this file until AGENTS.md is found."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "AGENTS.md").is_file() and (parent / "host_finetune").is_dir():
            return parent
    raise FileNotFoundError(
        "Could not find the repository root. Clone the repository and run "
        "this file from inside that clone."
    )


def handoff_root() -> Path:
    return Path(__file__).resolve().parents[1]
