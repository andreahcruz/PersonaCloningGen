"""Show validation social rows so prompt topics are not the placeholder instruction."""
from __future__ import annotations

import json
from pathlib import Path

ADMITTED = Path("experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl")


def main() -> None:
    shown = {"linkedin": 0, "x": 0}
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            medium = row.get("source")
            if row.get("split") != "validation" or medium not in shown or shown[medium] >= 6:
                continue
            shown[medium] += 1
            print("---", medium, row.get("id"), "tokens", row.get("tokens"))
            print("TITLE", (row.get("title") or "")[:240])
            print("INSTR", (row.get("instruction") or "")[:240])
            print("BODY", " ".join((row.get("body") or "").split())[:280])
            print()


if __name__ == "__main__":
    main()
