"""Export one medium and arm for reading. Does not include reserved source bodies."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
medium, adapter, arm = sys.argv[1:4]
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
    subject = row["prompt"].split("about: ", 1)[-1]
    parts.append(
        f"## {row['key']}\n\nSubject: {subject}\n\nFinished: {row['finished']}. Characters: {row['characters']}. Stop: {row['stop_reason']}.\n\n{row['answer']}\n"
    )
folder = EXP / "metrics/closeout_review"
folder.mkdir(parents=True, exist_ok=True)
path = folder / f"{adapter}_{arm}_{medium}.md"
path.write_text("\n".join(parts), encoding="utf-8")
print(path.name, len(rows), path.stat().st_size)
