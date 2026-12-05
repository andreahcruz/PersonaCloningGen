"""Print openings and endings for the development blogs."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw/blog_generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if row["id"] not in {"dev_blog_01", "dev_blog_03", "dev_blog_07"}:
        continue
    text = row["answer"]
    print("=" * 20, row["arm"], row["id"], row.get("stop_reason"), len(text.split()))
    print(text[:700])
    print("---")
    print(text[-400:])
    print()
