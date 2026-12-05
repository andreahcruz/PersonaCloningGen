import hashlib
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (root / "FRESH_V4_LABELS.jsonl").open(encoding="utf-8")]
print("fresh", hashlib.sha256((root / "FRESH_V4_LABELS.jsonl").read_bytes()).hexdigest())
print("regression", hashlib.sha256((root / "REGRESSION_LABELS.jsonl").read_bytes()).hexdigest())
print("accept", sum(bool(r["topic_accept"]) for r in rows), "of", len(rows))
for row in rows:
    if row["pilot_id"].endswith(("job_ad-02", "job_ad-03", "job_ad-04", "event_schedule-01", "event_schedule-03")):
        print(row["pilot_id"], row["source_document_id"], row["group_id"][:12])
