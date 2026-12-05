"""Write a label-concealed sample of screen drafts for reading."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
wanted = {
    ("ileave3632", "s-founder-blog"),
    ("ileave3632", "s-ai-blog"),
    ("ileave3632", "s-ai-x"),
    ("ileave3632", "s-retention-linkedin"),
    ("pass2", "s-founder-blog"),
    ("pass2", "s-ai-blog"),
    ("pass2", "s-ai-x"),
    ("pass2", "s-retention-linkedin"),
    ("dpo735", "s-founder-blog"),
    ("dpo735", "s-ai-blog"),
    ("dpo735", "s-ai-x"),
    ("dpo735", "s-retention-linkedin"),
    ("epoch1816", "s-founder-blog"),
    ("epoch1816", "s-ai-blog"),
    ("epoch1816", "s-ai-x"),
    ("epoch1816", "s-retention-linkedin"),
    ("joint120", "s-ai-x"),
    ("cov363", "s-founder-blog"),
}
rows = []
for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("template") != "direct":
        continue
    if (row["name"], row["key"]) in wanted:
        rows.append(row)
order = [
    "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10",
    "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8",
]
# Stable concealment: sort by hash of name+key so the file order is not adapter order.
rows.sort(key=lambda row: __import__("hashlib").sha256(f"{row['name']}|{row['key']}".encode()).hexdigest())
key = {}
lines = []
for code, row in zip(order, rows):
    key[code] = {"name": row["name"], "key": row["key"], "medium": row["medium"]}
    lines.append(f"## {code}\n\nRequest: {row['instruction']}\n\n{row['answer']}\n")
(EXP / "metrics/blind_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
(EXP / "metrics/blind_screen.md").write_text("\n".join(lines), encoding="utf-8")
print(len(rows))
