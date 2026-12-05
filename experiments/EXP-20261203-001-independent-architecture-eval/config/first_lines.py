"""Print the opening of each saved draft. Does not print reserved sources."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
medium = sys.argv[1]
adapter = sys.argv[2]
arm = sys.argv[3]
with (EXP / "raw/generations.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("medium") != medium or row.get("adapter") != adapter or row.get("arm") != arm:
            continue
        opening = " ".join((row.get("answer") or "").split())[:160]
        print(f"{row['key']} | {row['prompt'].split('about: ',1)[-1][:40]} | {opening}")
