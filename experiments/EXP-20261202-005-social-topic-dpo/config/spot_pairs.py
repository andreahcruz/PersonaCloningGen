"""Print one pair per topic for a manual spot check."""
import json
from collections import defaultdict
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "SOCIAL_TOPIC_PREFERENCE_DATASET.jsonl").open(encoding="utf-8") if line.strip()]
picked = {}
for row in rows:
    if row["category"] not in {"A", "D"}:
        continue
    key = (row["topic"], row["medium"])
    if key in picked:
        continue
    picked[key] = row
lines = []
for key in sorted(picked):
    row = picked[key]
    lines.append(f"## {row['medium']} {row['topic']} {row['category']}")
    lines.append(row["prompt"])
    lines.append("CHOSEN: " + " ".join(row["chosen"].split())[:320])
    lines.append("REJECTED: " + " ".join(row["rejected"].split())[:320])
    lines.append("")
(EXP / "metrics/spot_pairs.md").write_text("\n".join(lines), encoding="utf-8")
print(len(picked))
