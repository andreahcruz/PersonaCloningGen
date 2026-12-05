"""Count eligible preference articles. Do not generate rejections or train."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
PAIR_FILES = [
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_checkpoint250.jsonl",
    ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/selected_extra.jsonl",
    ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/pairs_a.jsonl",
    ROOT / "experiments/EXP-20261126-003-dpo-dataset-sensitivity/raw/pairs_b.jsonl",
    ROOT / "experiments/EXP-20261126-004-dpo-content-matched/raw/pairs.jsonl",
    ROOT / "experiments/EXP-20261127-002-dpo-controlled-termination/raw/pairs.jsonl",
]
ORDER = [
    "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
    "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    held_groups = set()
    held_ids = set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") in {"development", "confirmation"}:
            held_groups.add(row.get("group_id"))
            held_ids.add(row.get("id"))
    prior = {}
    for path in PAIR_FILES:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            if row.get("id"):
                prior.setdefault(row["id"], set()).add(path.parent.parent.name)
    sft_blog_ids = set()
    sft_tasks = {}
    sft_tokens = []
    for row in read_jsonl(SFT):
        sft_tasks[row.get("task")] = sft_tasks.get(row.get("task"), 0) + 1
        if row.get("source") == "blog" and row.get("split") == "train" and row.get("admission") == "admitted":
            sft_blog_ids.add(row.get("source_document_id"))
            if row.get("task") == "complete_article" and isinstance(row.get("supervised_tokens"), int):
                sft_tokens.append(row["supervised_tokens"])
    blogs = [
        row for row in read_jsonl(LEDGER)
        if row.get("source") == "blog" and row.get("disposition") == "admitted"
    ]
    by_split = {}
    for row in blogs:
        by_split[row.get("split")] = by_split.get(row.get("split"), 0) + 1
    train = [row for row in blogs if row.get("split") == "train" and (row.get("title") or "").strip()]
    families = {}
    for row in sorted(train, key=lambda item: int(str(item["id"]).split(":")[1])):
        families.setdefault(row["group_id"], row)
    eligible = []
    dropped_held = 0
    for group, row in families.items():
        if group in held_groups or row["id"] in held_ids:
            dropped_held += 1
            continue
        title = row["title"]
        eligible.append({
            "id": row["id"],
            "group_id": group,
            "dear": title.lower().startswith("dear saastr"),
            "in_checkpoint250": row["id"] in sft_blog_ids,
            "has_prior_rejection": row["id"] in prior,
        })
    reusable = [row["id"] for row in eligible if row["id"] in prior and prior[row["id"]]]
    base_reusable = [item for item in ORDER if item in {row["id"] for row in eligible}]
    extra_path = ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/selected_extra.jsonl"
    extra_ids = []
    if extra_path.exists():
        extra_ids = [row["id"] for row in read_jsonl(extra_path) if row.get("id")]
    record = {
        "ledger_admitted_blogs": len(blogs),
        "admitted_blogs_by_split": by_split,
        "titled_admitted_train_rows": len(train),
        "unique_titled_train_families": len(families),
        "families_excluded_for_development_or_confirmation": dropped_held,
        "eligible_preference_families": len(eligible),
        "eligible_dear_saastr": sum(row["dear"] for row in eligible),
        "eligible_conventional": sum(not row["dear"] for row in eligible),
        "eligible_seen_in_checkpoint250_blog_sft": sum(row["in_checkpoint250"] for row in eligible),
        "eligible_not_in_checkpoint250_blog_sft": sum(not row["in_checkpoint250"] for row in eligible),
        "checkpoint250_blog_source_ids": len(sft_blog_ids),
        "checkpoint250_task_counts": sft_tasks,
        "checkpoint250_complete_article_supervised_token_quantiles": {
            "n": len(sft_tokens),
            "p50": statistics.median(sft_tokens) if sft_tokens else None,
            "p90": sorted(sft_tokens)[int(0.9 * (len(sft_tokens) - 1))] if sft_tokens else None,
            "max": max(sft_tokens) if sft_tokens else None,
        },
        "historical_preference_ids": len(prior),
        "eligible_with_any_historical_preference_row": len(reusable),
        "original_12_still_eligible": base_reusable,
        "scale32_extra_ids": len(extra_ids),
        "eligible_without_a_base_rejection": len(eligible) - len({*ORDER, *extra_ids} & {row["id"] for row in eligible}),
        "note": "Eligible means one titled admitted train blog per source family, excluding development and confirmation families. A title alone does not admit a document. Confirmation text was not read. The 32-topic gold file was not read.",
    }
    (EXP / "metrics" / "corpus_audit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in record if key != "note"}, indent=2))


if __name__ == "__main__":
    main()
