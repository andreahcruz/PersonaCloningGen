import json
from collections import Counter
from pathlib import Path

p = Path("experiments/EXP-20261126-002-dpo-reproducibility/raw/generations.jsonl")
rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
print("n", len(rows))
print(Counter(row.get("arm") for row in rows))
print("keys", sorted(rows[0]))
topics = [
    json.loads(line)
    for line in Path("experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
dev = [row for row in topics if row.get("stage") == "development" and row.get("condition") == "p0"]
by_id = {row["prompt_id"]: row for row in dev}
for arm in sorted({row.get("arm") for row in rows}):
    group = [row for row in rows if row.get("arm") == arm]
    matched = 0
    seed_mismatch = 0
    missing_topic = 0
    for row in group:
        topic = by_id.get(row.get("prompt_id"))
        if topic is None:
            missing_topic += 1
            continue
        if int(row.get("seed")) != int(topic["seed"]):
            seed_mismatch += 1
            continue
        matched += 1
    print(arm, "rows", len(group), "matched", matched, "seed_mismatch", seed_mismatch, "missing_topic", missing_topic)
