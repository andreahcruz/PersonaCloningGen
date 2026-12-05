import json
from collections import Counter
from pathlib import Path
path = Path(__file__).resolve().parents[1] / "raw/runs.jsonl"
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
print(Counter(row["phase"] for row in rows))
for row in rows:
    if row["phase"] in {"prefix", "panel", "decode", "smoke", "throughput"}:
        print(row["phase"], row.get("key"), row.get("stop_reason"), row.get("generated_tokens"), row.get("seconds"), row.get("words", len((row.get("answer") or "").split())))
