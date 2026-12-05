import json
from pathlib import Path
root = Path(".")
topics = [json.loads(line) for line in Path("experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
dev = {row["id"] for row in topics if row.get("stage") == "development"}
conf = {row["id"] for row in topics if row.get("stage") == "confirmation"}
ledger = {}
for line in Path("experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        ledger[row["id"]] = row.get("split")
print("dev in ledger", sum(item in ledger for item in dev), "dev train", sum(ledger.get(item) == "train" for item in dev))
print("conf in ledger", sum(item in ledger for item in conf), "conf train", sum(ledger.get(item) == "train" for item in conf))
order = ["blog:3","blog:236","blog:460","blog:679","blog:929","blog:1198","blog:1565","blog:1842","blog:2189","blog:2527","blog:2850","blog:3146"]
groups = {}
for line in Path("experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row["id"] in order:
        groups.setdefault(row["group_id"], []).append(row["id"])
print("original groups", {key: value for key, value in groups.items() if len(value) > 1} or "all distinct")
print("missing splits", {item: ledger.get(item) for item in order})
