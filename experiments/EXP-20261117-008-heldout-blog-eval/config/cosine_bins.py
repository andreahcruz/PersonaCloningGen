import json
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw/eligible_heldout.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for cut in (0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.79):
    print(cut, sum(row["nearest_training_cosine"] >= cut for row in rows))
top = sorted(rows, key=lambda row: row["nearest_training_cosine"], reverse=True)[:8]
for row in top:
    print(row["nearest_training_cosine"], row["id"], row["stratum"], row["in_generation_sample"], row["title"][:80])
