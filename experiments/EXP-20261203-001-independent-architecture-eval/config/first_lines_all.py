"""Opening line for every saved draft, for the reading log."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = []
with (EXP / "raw/generations.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            rows.append(json.loads(line))
rows.sort(key=lambda row: (row["medium"], row["arm"], row["adapter"], row["seed"]))
parts = []
for row in rows:
    if row["arm"] in {"A", "B", "C"} and row["medium"] in {"x", "linkedin", "blog"}:
        continue
    subject = row["prompt"].split("about: ", 1)[-1][:80]
    opening = " ".join((row.get("answer") or "").split())[:180]
    parts.append(f"{row['adapter']}|{row['arm']}|{row['key']}|fin={row['finished']}|{subject}|{opening}")
path = EXP / "metrics/closeout_review/architecture_openings.txt"
path.write_text("\n".join(parts), encoding="utf-8")
print(len(parts), path.stat().st_size)
