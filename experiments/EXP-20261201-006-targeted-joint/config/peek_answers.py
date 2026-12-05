"""Print selected drafts for the qualitative note."""
import json
from pathlib import Path

want = {
    ("pass2", "blog-a"),
    ("pass2", "blog-fact"),
    ("pass2", "x-topic"),
    ("base", "blog-fact"),
    ("joint-120", "blog-a"),
    ("joint-120", "blog-fact"),
    ("joint-180", "blog-fact"),
    ("joint-180", "blog-counter"),
    ("joint-180", "missing"),
    ("joint-180", "distractor"),
    ("joint-180", "x-topic"),
    ("joint-180", "associate"),
    ("joint-60", "li-topic"),
}
rows = [json.loads(line) for line in Path("experiments/EXP-20261201-006-targeted-joint/raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    key = (row["adapter"], row["key"])
    if key not in want:
        continue
    print("\n====", row["adapter"], row["key"], "tokens", row["tokens"], "ceiling", row["hit_ceiling"])
    print(row["answer"][:1400])
