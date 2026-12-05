"""Print short windows around accepted topic anchors. Does not relabel."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    rows = defaultdict(list)
    with (EXP / "raw/coverage_curriculum.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("kind") == "topic":
                rows[row.get("topic")].append(row.get("output") or "")
    rng = random.Random(2986952)
    lines = []
    for topic in sorted(rows):
        lines.append(f"## {topic} n={len(rows[topic])}")
        sample = rows[topic][:]
        rng.shuffle(sample)
        for text in sample[:4]:
            snippet = " ".join(text.split())
            lines.append(snippet[:220])
        lines.append("")
    (EXP / "metrics/label_audit.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"topics {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
