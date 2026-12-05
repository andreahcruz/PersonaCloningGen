"""Conceal checkpoint names for the screen reading."""
import json
import random
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
rows = []
with (EXP / "raw/generations_screen.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        if row["name"] in {"step_0057", "step_0086"}:
            rows.append(row)
random.Random(2988201).shuffle(rows)
key = {}
lines = ["# Blind screen", ""]
for index, row in enumerate(rows, start=1):
    code = f"S{index:02d}"
    key[code] = {"name": row["name"], "key": row["key"], "medium": row["medium"], "subject": row["subject"]}
    lines.append(f"## {code} medium={row['medium']} chars={len(row['answer'])}")
    lines.append(row["subject"])
    lines.append(row["answer"].strip())
    lines.append("")
(EXP / "metrics/screen_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
(EXP / "metrics/screen_blind.md").write_text("\n".join(lines), encoding="utf-8")
print(len(rows))
