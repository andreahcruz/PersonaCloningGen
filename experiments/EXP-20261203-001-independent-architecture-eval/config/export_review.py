"""Export saved drafts for reading. Does not include reserved source bodies."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
medium = sys.argv[1]
adapter = sys.argv[2] if len(sys.argv) > 2 else "base"
arm = sys.argv[3] if len(sys.argv) > 3 else "A"
rows = []
with (EXP / "raw/generations.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("medium") == medium and row.get("adapter") == adapter and row.get("arm") == arm:
            rows.append(row)
rows.sort(key=lambda row: row["seed"])
parts = []
for row in rows:
    parts.append(f"## {row['key']}\n\nPrompt: {row['prompt']}\n\nCharacters: {row['characters']}. Finished: {row['finished']}.\n\n{row['answer']}\n")
destination = EXP / "metrics" / f"review_{adapter}_{arm}_{medium}.md"
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text("\n".join(parts), encoding="utf-8")
print(destination, len(rows))
