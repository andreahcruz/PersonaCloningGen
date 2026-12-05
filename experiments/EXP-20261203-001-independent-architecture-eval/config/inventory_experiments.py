"""Index experiment manifests. Does not score and does not read reserved bodies."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]


def grab(text: str, key: str) -> str | None:
    prefix = key + ":"
    for line in text.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip().strip('"')
    return None


def main() -> None:
    rows = []
    for manifest in sorted((ROOT / "experiments").glob("EXP-*/manifest.yaml")):
        text = manifest.read_text(encoding="utf-8", errors="replace")
        notes = manifest.parent / "notes.md"
        question = ""
        if notes.is_file():
            for line in notes.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("Question:"):
                    question = line.split(":", 1)[1].strip()
                    break
        rows.append({
            "experiment_id": manifest.parent.name,
            "status": grab(text, "status"),
            "timestamp": grab(text, "timestamp"),
            "hypothesis": question or None,
            "manifest": str(manifest.relative_to(ROOT)).replace("\\", "/"),
        })
    destination = EXP / "CANONICAL_EXPERIMENT_REGISTRY.json"
    destination.write_text(json.dumps({"experiments": rows, "count": len(rows)}, indent=2), encoding="utf-8")
    print(json.dumps({"experiments": len(rows)}))


if __name__ == "__main__":
    main()
