import json
from pathlib import Path
rows = [json.loads(line) for line in Path("experiments/EXP-20261126-007-dpo-full-document/metrics/full_5137_steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
by = {}
for row in rows:
    by.setdefault(row["pair_id"], []).append(row["step_seconds"])
for key, values in by.items():
    tokens = rows[[r["pair_id"] for r in rows].index(key)]
    print(key, "n_c", tokens["chosen_completion_tokens"], "n_r", tokens["rejected_completion_tokens"], "sec", round(sum(values)/len(values), 2))
print("mean step", round(sum(r["step_seconds"] for r in rows)/len(rows), 2))
