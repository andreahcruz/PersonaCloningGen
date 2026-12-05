"""Print a short sample of accepted and near-miss topic labels."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROWS = EXP / "raw/social_topics.jsonl"


def clip(text: str) -> str:
    return " ".join((text or "").split()[:28])


def main() -> None:
    rows = [json.loads(line) for line in ROWS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(2986951)
    by_topic = defaultdict(list)
    for row in rows:
        by_topic[row["topic"]].append(row)
    for topic, items in sorted(by_topic.items(), key=lambda item: -len(item[1])):
        rng.shuffle(items)
        print(f"\n## {topic} n={len(items)}")
        for row in items[:3]:
            print(f"  {row['medium']} {row['source_document_id']} score={row['score']} margin={row['margin']} second={row['second_topic']}")
            print(f"    {clip(row['output'])}")


if __name__ == "__main__":
    main()
