"""Write Panel B step-735 answers for the topic reading."""
import json
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
rows = []
with (EXP / "raw/generations_baseline.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            rows.append(json.loads(line))
rows.sort(key=lambda row: (row["key"], row["seed"]))
lines = ["# Panel B step 735", ""]
for row in rows:
    if str(row["key"]).endswith("-s17"):
        continue
    lines.append(f"## {row['key']} chars={len(row['answer'])} stop={row['stop_reason']} tokens={row['tokens']}")
    lines.append(row["subject"])
    lines.append(row["answer"].strip())
    lines.append("")
(EXP / "metrics/panel_b_step735.md").write_text("\n".join(lines), encoding="utf-8")
print(len(rows))
