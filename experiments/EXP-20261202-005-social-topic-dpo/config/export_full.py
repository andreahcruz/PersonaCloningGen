import json
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
rows = []
with (EXP / "raw/generations_full.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            rows.append(json.loads(line))
rows.sort(key=lambda row: (row["medium"] != "x", row["stage"], row["key"]))
lines = ["# step 86 full panels", ""]
for row in rows:
    lines.append(f"## {row['stage']} {row['key']} chars={len(row['answer'])} stop={row['stop_reason']}")
    lines.append(row["subject"])
    lines.append(row["answer"].strip())
    lines.append("")
(EXP / "metrics/step86_full.md").write_text("\n".join(lines), encoding="utf-8")
print(len(rows))
