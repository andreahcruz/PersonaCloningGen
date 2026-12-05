"""Classify source-family exposure without printing article text."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
INCLUDED = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl"


def rows(path: Path):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def main() -> None:
    family_split = {}
    for row in rows(LEDGER):
        if row.get("source") == "blog" and row.get("group_id"):
            family_split[row["group_id"]] = row.get("split")
    split_counts = Counter(family_split.values())
    train_visits = {row.get("group_id") for row in rows(EXEC) if row.get("group_id")}
    topics = list(rows(TOPICS))
    by_stage = defaultdict(list)
    for row in topics:
        by_stage[row.get("stage")].append(row)
    test_rows = list(rows(TEST))
    included = {row.get("group_id") for row in rows(INCLUDED) if row.get("group_id")}

    def family_status(items):
        splits = Counter(family_split.get(row.get("group_id"), "missing") for row in items)
        visited = sum(1 for row in items if row.get("group_id") in train_visits)
        return {"n": len(items), "family_splits": dict(splits), "in_checkpoint250_visits": visited}

    report = {
        "ledger_blog_families": len(family_split),
        "family_split_counts": dict(split_counts),
        "checkpoint250_visit_families": len(train_visits),
        "visit_families_not_train": sum(1 for gid in train_visits if family_split.get(gid) not in (None, "train")),
        "development": family_status(by_stage["development"]),
        "confirmation": family_status(by_stage["confirmation"]),
        "consumed_32": family_status(test_rows),
        "included_train_families": len(included),
        "confirmation_families_also_development": len(
            {row["group_id"] for row in by_stage["confirmation"]}
            & {row["group_id"] for row in by_stage["development"]}
        ),
        "confirmation_families_in_test": len(
            {row["group_id"] for row in by_stage["confirmation"]}
            & {row["group_id"] for row in test_rows}
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
