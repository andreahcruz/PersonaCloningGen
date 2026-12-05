import collections
import json
from pathlib import Path

path = Path("experiments/EXP-20261115-003-expanded-coverage-proposal/FRESH_V3_LABELS.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
print("n", len(rows), collections.Counter(row["format"] for row in rows))
print("abstain", collections.Counter((row["format"], row["abstain"]) for row in rows))
print("rules", collections.Counter(row.get("abstain_rule") for row in rows))
print("angles", sum(bool(row.get("angle")) for row in rows))
for row in rows:
    if row["abstain"] or (row.get("risks") and any("promot" in item.lower() or "job" in item.lower() or "event" in item.lower() for item in row["risks"])):
        print(row["pilot_id"], row["words"], row.get("topic"), row.get("abstain_rule"), row.get("risks"))
