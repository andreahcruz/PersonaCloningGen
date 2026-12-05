"""Freeze validation title-only topics. Does not read test article bodies."""
from __future__ import annotations

import json
from pathlib import Path

from common import EXP, PRIOR, ROOT

LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
EXCLUDED_FILES = [
    PRIOR / "FROZEN_TEST_SAMPLE.jsonl",
    ROOT / "experiments/EXP-20261120-001-style-first-panel/FROZEN_PANEL.jsonl",
    ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl",
    ROOT / "experiments/EXP-20261120-003-stylevector-steering/FROZEN_EVALUATION_TOPICS.jsonl",
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def spread(rows: list[dict], count: int) -> list[dict]:
    picked = []
    used = set()
    for index in range(count):
        cursor = min(len(rows) - 1, int(index * len(rows) / count))
        while cursor < len(rows) and rows[cursor]["id"] in used:
            cursor += 1
        if cursor >= len(rows):
            raise SystemExit("not enough topics to spread")
        used.add(rows[cursor]["id"])
        picked.append(rows[cursor])
    return picked


def main() -> None:
    train_groups = {row["group_id"] for row in read_jsonl(PRIOR / "raw/included_train.jsonl")}
    excluded = set()
    for path in EXCLUDED_FILES:
        excluded |= {row.get("id") or row.get("source_id") for row in read_jsonl(path)}
    buckets = {"dear_saastr": [], "conventional": []}
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog" or row.get("split") != "validation" or row.get("disposition") != "admitted":
            continue
        if not row.get("title") or row.get("group_id") in train_groups or row.get("id") in excluded:
            continue
        kind = "dear_saastr" if row["title"].lower().startswith("dear saastr") else "conventional"
        buckets[kind].append(row)
    for kind in buckets:
        buckets[kind].sort(key=lambda row: row["id"])
    # Eligible Dear SaaStr validation rows are too few for 12 and 12 after the prior panels.
    # Each stage takes half of that pool and fills the rest from conventional blogs, still 24 and 24.
    dear_each = len(buckets["dear_saastr"]) // 2
    if dear_each < 8 or len(buckets["conventional"]) < 2 * (24 - dear_each):
        raise SystemExit(f"topic pools are too small: { {key: len(value) for key, value in buckets.items()} }")
    topics = []
    remaining = {kind: list(rows) for kind, rows in buckets.items()}
    for stage in ("development", "confirmation"):
        plan = {"dear_saastr": dear_each, "conventional": 24 - dear_each}
        chosen = []
        for kind, count in plan.items():
            if len(remaining[kind]) < count:
                raise SystemExit(f"not enough {kind} topics for {stage}: {len(remaining[kind])}")
            picked = spread(remaining[kind], count)
            chosen.extend(picked)
            used = {row["id"] for row in picked}
            remaining[kind] = [row for row in remaining[kind] if row["id"] not in used]
        chosen.sort(key=lambda row: row["id"])
        base = 20261121 if stage == "development" else 20261221
        for index, row in enumerate(chosen):
            topics.append({
                "stage": stage,
                "prompt_id": f"{stage}:{index:02d}",
                "id": row["id"],
                "group_id": row["group_id"],
                "title": row["title"],
                "stratum": "dear_saastr" if row["title"].lower().startswith("dear saastr") else "conventional",
                "seed": base + index,
                "instruction": "Write a blog post in the style of Jason Lemkin about: " + row["title"],
            })
    (EXP / "FROZEN_EVALUATION_TOPICS.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in topics), encoding="utf-8"
    )
    print(json.dumps({"topics": len(topics), "pools": {key: len(value) for key, value in buckets.items()}}))


if __name__ == "__main__":
    main()
