"""Print the development-panel fields needed for the decision. Does not rescore."""
import json
from pathlib import Path

rows = json.loads(Path("experiments/EXP-20261201-006-targeted-joint/metrics/scored.json").read_text(encoding="utf-8"))
keys = ["associate", "blog-fact", "blog-counter", "distractor", "missing", "x-topic", "x-fact", "li-topic", "blog-a", "blog-b", "blog-c"]
for row in rows:
    if row["key"] not in keys:
        continue
    print(
        f"{row['adapter']:10} {row['key']:14} words={row['words']:4} chars={row['validation']['characters']:5} "
        f"ceil={row['hit_ceiling']} complete={row['validation']['complete']} "
        f"need={row['need_hits']} forbid={row['forbid_hits']} near={row['forbid_near_hits']} "
        f"style={row.get('style_distance')}"
    )
