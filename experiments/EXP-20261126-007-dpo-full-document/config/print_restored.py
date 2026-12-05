import json
from pathlib import Path

want = {"blog:236", "blog:460", "blog:1842", "blog:2189"}
rows = [
    json.loads(line)
    for line in Path("experiments/EXP-20261126-007-dpo-full-document/metrics/termination.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip() and json.loads(line).get("id") in want
]
for row in rows:
    print(row["arm"], row["id"], "final", row["sentence_final"], "end", round(row["end_eos"], 3), "interior", None if row.get("interior_eos") is None else round(row["interior_eos"], 3))
