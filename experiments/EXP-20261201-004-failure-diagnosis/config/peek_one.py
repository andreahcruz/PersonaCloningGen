import json
from pathlib import Path

wanted = {("base", "repeat", "ladder"), ("synthetic", "blog-counter", "ladder"), ("synthetic", "blog-fact", "ladder"), ("pass2", "x-topic", "ladder"), ("pass2", "blog-plain", "ladder")}
rows = [json.loads(line) for line in Path("experiments/EXP-20261201-004-failure-diagnosis/raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    key = (row["adapter"], row["key"], row.get("setting"))
    if key not in wanted:
        continue
    print("---", key, "chars", len(row["answer"]))
    print(row["answer"][:600].replace("\n", " / "))
    print()
