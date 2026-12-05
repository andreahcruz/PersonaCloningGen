"""Write run artifacts to a caller-selected directory.

Set COLAB_OUTPUT_DIR to a Google Drive path when a Colab session must
survive a disconnect. The default is handoffs/colab_research/results/local.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from shared.repo import handoff_root


def output_dir(method_id: str) -> Path:
    override = os.environ.get("COLAB_OUTPUT_DIR", "").strip()
    root = Path(override).expanduser() if override else handoff_root() / "results" / "local"
    destination = root / method_id
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
