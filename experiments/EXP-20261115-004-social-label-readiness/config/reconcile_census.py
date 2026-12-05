"""Reconcile admitted train documents with the one-pass visit count.

Does not change splits or start training. The nine-row difference is the
batch-size remainder, identified here by source id.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
DESIGN = ROOT / "experiments/EXP-20261115-001-complete-document-sft/config/execution_dataset.jsonl"
ROUNDUPS = {"blog:2126", "blog:2998"}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    ledger = {row["id"]: row for row in read_jsonl(LEDGER)}
    admitted = [row for row in read_jsonl(ADMITTED)]
    by_split = collections.Counter((row["source"], row["split"]) for row in admitted)
    train = [row for row in admitted if row["split"] == "train"]
    train_ids = {row["id"] for row in train}
    design_ids = set()
    for row in read_jsonl(DESIGN):
        if row.get("split") != "validation":
            design_ids.add(row["source_document_id"])
    missing_design = sorted(train_ids - design_ids)
    unused = collections.Counter(item.split(":", 1)[0] for item in missing_design)
    x_train = [row for row in train if row["source"] == "x"]
    shortest = sorted(x_train, key=lambda row: (ledger[row["id"]]["supervised_tokens"], row["id"]))[:9]
    blogs = []
    for doc_id in missing_design:
        if not doc_id.startswith("blog:"):
            continue
        item = ledger[doc_id]
        blogs.append({
            "id": doc_id,
            "title": item.get("title"),
            "words": len(item.get("body", "").split()) if item.get("body") else None,
            "supervised_tokens": item["supervised_tokens"],
            "split": item["split"],
            "group_id": item["group_id"],
            "session_roundup": doc_id in ROUNDUPS,
        })
    # Ledger rows may omit body. Titles and tokens come from the coverage ledger fields.
    for blog in blogs:
        source = next(row for row in train if row["id"] == blog["id"])
        blog["title"] = source.get("title") or blog["title"]
        blog["words"] = len(source["body"].split())
    ordinary = [blog for blog in blogs if not blog["session_roundup"]]
    roundups = [blog for blog in blogs if blog["session_roundup"]]
    social_unused = [doc_id for doc_id in missing_design if not doc_id.startswith("blog:")]
    non_train_unused = [doc_id for doc_id in social_unused if ledger[doc_id]["split"] != "train"]
    report = {
        "admitted_rows": len(admitted),
        "admitted_by_source_split": {f"{source}:{split}": count for (source, split), count in sorted(by_split.items())},
        "admitted_train_documents": len(train),
        "admitted_train_by_source": dict(collections.Counter(row["source"] for row in train)),
        "sum_of_format_counts": sum(collections.Counter(row["source"] for row in train).values()),
        "remainder_mod_16": len(train) % 16,
        "one_pass_visits_after_dropping_remainder": len(train) - (len(train) % 16),
        "shortest_train_x_dropped_only_for_batch_divisibility": [
            {
                "id": row["id"],
                "supervised_tokens": ledger[row["id"]]["supervised_tokens"],
                "words": len(row["body"].split()),
                "split": row["split"],
                "group_id": row["group_id"],
                "exclusion_rule": "shortest admitted-train X posts until the visit count is divisible by 16",
            }
            for row in shortest
        ],
        "unused_admitted_train_vs_design_a": unused,
        "ordinary_additional_blogs": ordinary,
        "ordinary_additional_blog_tokens": sum(blog["supervised_tokens"] for blog in ordinary),
        "session_roundups_held_out": roundups,
        "session_roundup_tokens": sum(blog["supervised_tokens"] for blog in roundups),
        "unused_admitted_social_not_train": non_train_unused,
        "unused_social_all_have_train_split": not non_train_unused,
    }
    path = OUT / "metrics" / "census.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "train": report["admitted_train_documents"],
        "remainder": report["remainder_mod_16"],
        "visits": report["one_pass_visits_after_dropping_remainder"],
        "ordinary_blogs": len(ordinary),
        "roundups": [item["id"] for item in roundups],
        "unused": report["unused_admitted_train_vs_design_a"],
        "non_train_unused": non_train_unused,
        "dropped": [(item["id"], item["supervised_tokens"], item["words"]) for item in report["shortest_train_x_dropped_only_for_batch_divisibility"]],
    }, indent=2))


if __name__ == "__main__":
    main()
