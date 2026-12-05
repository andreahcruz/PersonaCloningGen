"""Count blog families and checkpoint-250 tasks. No generation."""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
REUSE = [
    ROOT / "experiments/EXP-20261127-005-dpo-scale-128/raw/pairs.jsonl",
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
    ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/rejected_extra.jsonl",
]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    held = set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") in {"development", "confirmation"}:
            held.add(row.get("group_id"))
            held.add(row.get("id"))
    families = {}
    excluded = Counter()
    for row in read_jsonl(LEDGER):
        if row.get("source") != "blog":
            continue
        if row.get("disposition") != "admitted":
            excluded["unadmitted_blog"] += 1
            continue
        if row.get("split") != "train":
            excluded[f"split_{row.get('split')}"] += 1
            continue
        if not (row.get("title") or "").strip():
            excluded["untitled"] += 1
            continue
        if row.get("group_id") in held or row.get("id") in held:
            excluded["held_out_key"] += 1
            continue
        families.setdefault(row["group_id"], row)
    reusable = set()
    for path in REUSE:
        if path.exists():
            for row in read_jsonl(path):
                if row.get("rejected"):
                    reusable.add(row["id"])
    tasks = Counter()
    splits = Counter()
    sft_rows = 0
    for row in read_jsonl(SFT):
        sft_rows += 1
        tasks[row.get("task")] += 1
        splits[f"{row.get('source')}|{row.get('split')}|{row.get('admission')}"] += 1
    usage = shutil.disk_usage(ROOT)
    record = {
        "eligible_blog_families": len(families),
        "eligible_with_existing_rejection_id": sum(row["id"] in reusable for row in families.values()),
        "ledger_exclusions": dict(excluded),
        "execution_rows": sft_rows,
        "execution_tasks": dict(tasks),
        "execution_source_split_admission": dict(splits),
        "disk_free_gib": round(usage.free / (1024 ** 3), 1),
    }
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
