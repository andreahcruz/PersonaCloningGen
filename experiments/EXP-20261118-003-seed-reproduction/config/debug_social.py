import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
TRAIN = Path(__file__).resolve().parents[1] / "FROZEN_EXECUTION_TRAIN.jsonl"
families = set()
ids = set()
with TRAIN.open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        families.add(row["group_id"])
        ids.add(row["source_document_id"])
counts = Counter()
topics = Counter()
with LEDGER.open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if row.get("source") != "x" or row.get("disposition") != "admitted":
            continue
        topic = (row.get("topic") or "").strip()
        key = (
            row.get("split"),
            row.get("authorship"),
            topic.lower() in {"a saas founder takeaway", "a short saas observation", "this topic"},
            row.get("group_id") in families,
            row["id"] in ids,
        )
        counts[key] += 1
        if row.get("split") in {"validation", "test"} and row.get("group_id") not in families:
            topics[topic[:60]] += 1
print("keys", len(counts))
for key, count in counts.most_common(12):
    print(count, key)
print("heldout topics", topics.most_common(8))
