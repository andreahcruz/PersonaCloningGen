import json
from pathlib import Path
steps = [json.loads(line) for line in Path("experiments/EXP-20261127-005-dpo-scale-128/metrics/steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in steps:
    if row["loss"] >= 1e-3 or row["preference_accuracy"] == 0:
        print(row["step"], row["pair_id"], round(row["loss"], 4), round(row["preference_margin"], 3), row["first_visit"])
