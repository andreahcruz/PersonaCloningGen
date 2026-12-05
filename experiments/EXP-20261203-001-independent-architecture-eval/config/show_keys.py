"""Show selected saved drafts by key."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
wanted = set(sys.argv[1:])
with (EXP / "raw/generations.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("key") in wanted and row.get("adapter") == "base" and row.get("arm") == "A":
            print("=" * 20)
            print(row["key"], "finished", row["finished"], "chars", row["characters"])
            print(row["prompt"])
            print(row["answer"][:1200])
            print()
