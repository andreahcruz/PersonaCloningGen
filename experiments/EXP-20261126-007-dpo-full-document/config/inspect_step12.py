import json
from pathlib import Path

rows = [
    json.loads(line)
    for line in Path("experiments/EXP-20261126-002-dpo-reproducibility/raw/generations.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
ids = sorted(row["prompt_id"] for row in rows if row["arm"] == "seed_299_step12")
print("step12", ids)
out = Path("experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl")
if out.exists():
    copied = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    from collections import Counter
    print(Counter(row["arm"] for row in copied))
adapter = Path("experiments/EXP-20261126-002-dpo-reproducibility/raw/seed_299/step_12/adapter")
print("adapter", adapter.exists(), list(adapter.glob("*"))[:8] if adapter.exists() else None)
