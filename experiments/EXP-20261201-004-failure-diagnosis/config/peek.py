import json
from pathlib import Path

wanted = {
    ("base", "associate"),
    ("base", "rewrite"),
    ("base", "x-fact"),
    ("base", "x-topic"),
    ("base", "blog-fact"),
    ("cp250", "repeat"),
    ("cp250", "rewrite"),
    ("pass2", "repeat"),
    ("pass2", "x-topic"),
    ("pass2", "blog-counter"),
    ("dpo-pass1", "repeat"),
}
rows = [json.loads(line) for line in Path("experiments/EXP-20261201-004-failure-diagnosis/raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if row.get("setting") != "ladder":
        continue
    if (row["adapter"], row["key"]) not in wanted:
        continue
    print("---", row["adapter"], row["key"], row["tokens"], "chars", len(row["answer"]))
    print(row["answer"][:500].replace("\n", " / "))
    print()
