import json
from collections import Counter
from pathlib import Path
rows = [json.loads(line) for line in (Path(__file__).resolve().parents[1] / "raw" / "batch_outcomes.jsonl").open(encoding="utf-8") if line.strip()]
for count in (0, 1, 2):
    subset = [row for row in rows if row["repair_count"] == count]
    print(count, dict(Counter(row["final_decision"] for row in subset)))
