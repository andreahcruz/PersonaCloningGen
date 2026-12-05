import json
from pathlib import Path

rows = [json.loads(line) for line in Path("experiments/EXP-20261201-004-failure-diagnosis/raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if row.get("setting") == "ladder":
        continue
    if row.get("kind") == "likelihood":
        print(row["adapter"], row["key"], row["setting"], "correct", row["correct"], "wrong", row["wrong"], "delta", row["correct_minus_wrong"], "prefix", row.get("prompt_prefix"))
        continue
    print("---", row["adapter"], row["key"], row["setting"], "tokens", row["tokens"], "prefix", row.get("prompt_prefix"))
    print((row.get("answer") or "")[:450].replace("\n", " / "))
    print()
