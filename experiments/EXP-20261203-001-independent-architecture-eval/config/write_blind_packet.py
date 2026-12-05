"""Blinded packet for a later human reading. The key stays beside it and must be withheld from the rater."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = []
with (EXP / "raw/generations.jsonl").open(encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            rows.append(json.loads(line))
rows.sort(key=lambda row: (row["medium"], row["seed"], row["adapter"], row["arm"]))
folder = EXP / "metrics/blinded_review"
folder.mkdir(parents=True, exist_ok=True)
packet = []
key = []
for index, row in enumerate(rows, start=1):
    blind_id = f"R{index:04d}"
    packet.append({
        "blind_id": blind_id,
        "medium": row["medium"],
        "prompt": row["prompt"],
        "answer": row["answer"],
    })
    key.append({
        "blind_id": blind_id,
        "adapter": row["adapter"],
        "arm": row["arm"],
        "request_id": row["key"],
    })
(folder / "packets.jsonl").write_text("\n".join(json.dumps(row) for row in packet) + "\n", encoding="utf-8")
(folder / "KEY.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
(folder / "README.md").write_text(
    "Give a human rater packets.jsonl only. Withhold KEY.json until the ratings are recorded. "
    "The packets are the 495 saved drafts. They are not a new sample.\n",
    encoding="utf-8",
)
print(len(packet))
