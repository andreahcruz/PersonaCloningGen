"""See whether the generated tweet lines occur in the frozen training text."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "experiments/EXP-20261117-006-all-blog-sft/FROZEN_TRAINING_MANIFEST.jsonl"
NEEDLES = ["t.co/BRwYFfZS7L", "t.co/6z8LQ9WVpF", "pic.twitter.com/IaPcNqV9Qb", "pic.twitter.com/9uXw6c0QZp", "@jasonlk", "pic.twitter.com"]
counts = {needle: [] for needle in NEEDLES}
for line in TRAIN.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row["task"] != "complete_article":
        continue
    for needle in NEEDLES:
        if needle in row["output"]:
            counts[needle].append(row["source_document_id"])
for needle, ids in counts.items():
    print(needle, len(ids), ids[:8])
