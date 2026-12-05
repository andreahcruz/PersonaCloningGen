import json
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw/eligible_heldout.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
row = max(rows, key=lambda item: item["nearest_training_cosine"])
print(row["id"], row["nearest_training_cosine"], row["stratum"], row["title"][:120])
