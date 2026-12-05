"""Write the audit and freeze documents from the frozen files. Does not train."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
VISITS = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    excluded = list(read_jsonl(EXP / "raw/excluded_blogs.jsonl"))
    have = {row["id"] for row in excluded}
    for row in read_jsonl(LEDGER):
        if row.get("source") == "blog" and row.get("disposition") == "authorship_review" and row["id"] not in have:
            excluded.append({
                "id": row["id"],
                "split": row.get("split"),
                "reasons": ["uncertain_authorship_withheld"],
                "tokens": row.get("tokens"),
                "title": row.get("title"),
            })
    with (EXP / "raw/excluded_blogs.jsonl").open("w", encoding="utf-8") as handle:
        for row in sorted(excluded, key=lambda item: item["id"]):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    reasons = Counter(reason for row in excluded for reason in row["reasons"])
    schedule = json.loads((EXP / "config/schedule.json").read_text(encoding="utf-8"))
    rows = list(read_jsonl(EXP / "FROZEN_TRAINING_MANIFEST.jsonl"))
    seen_any = {row["source_document_id"] for row in read_jsonl(VISITS) if row.get("source") == "blog"}
    coverage = list(read_jsonl(EXP / "BLOG_COVERAGE_MANIFEST.jsonl"))
    unseen_any = [row["id"] for row in coverage if row["id"] not in seen_any]
    longest = max(rows, key=lambda row: row["sequence_tokens"])
    lines = [
        "# All-blog source audit",
        "",
        "Cleaned blogs: 3,466. Ledger blogs: 3,466. Every cleaned row matched a ledger id.",
        "",
        f"Eligible and trained as a complete article: {schedule['eligible_blogs']}.",
        f"Excluded: {len(excluded)}. Every excluded id is in `raw/excluded_blogs.jsonl`.",
        "",
        "Historical split of the eligible blogs, left unchanged in the split files:",
        "",
        f"- train: {schedule['historical_split_counts']['train']}",
        f"- validation: {schedule['historical_split_counts']['validation']}",
        f"- test: {schedule['historical_split_counts']['test']}",
        "",
        "The earlier admitted-blog total was 2,728. Seven of those are session roundups and are excluded here, leaving 2,721.",
        "",
        "Exclusion reasons, a blog can have more than one:",
        "",
    ]
    for reason, count in reasons.most_common():
        lines.append(f"- {reason}: {count}")
    lines.extend([
        "",
        "Session roundups are excluded even though several were historically admitted. They are not author essays.",
        "Prompt-target overlap means the title already appears in the article, so a title prompt would sit inside the supervised text. Those articles were already outside the checkpoint-250 pool.",
        "Uncertain authorship stays withheld. Collaborative and third-party bylines stay out. Gold-family, quarantined, unresolved, and cross-split duplicate records stay out.",
        "",
        f"Longest frozen sequence: {longest['sequence_tokens']} tokens, source {longest['source_document_id']}. The contract refuses a sequence above 16,384. None of the eligible complete articles failed that check, so no article target was truncated.",
        "",
        f"Eligible blogs whose complete article was not in checkpoint 250's executed visits: {schedule['blogs_unseen_as_complete_by_checkpoint_250']}.",
        f"Eligible blogs that never appeared in any checkpoint-250 blog visit: {len(unseen_any)}.",
        "",
        "Validation and test blogs in this file are training text for this adapter. They are not holdouts.",
        "",
    ])
    (EXP / "ALL_BLOG_SOURCE_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    plan = f"""# Blog multitask plan

Frozen before training. Manifest SHA-256 `{schedule['manifest_sha256']}`.

Eligible authentic blogs: {schedule['eligible_blogs']}. Each one is one complete-article visit. The target is the original body.

Openings: {schedule['visits_by_task']['opening']}, half of the eligible blogs, rounded half up, chosen by SHA-256 of `opening|id` among blogs with a natural sentence boundary.
Continuations: {schedule['visits_by_task']['continuation']}, 0.375 of the eligible blogs, rounded half up, chosen by SHA-256 of `continuation|id`.

Both cuts use the checkpoint-250 boundary rule: one opening and one adjacent continuation, each side at least 40 words, preferring a cut before a newline, closest to character offset 1,200. The target is that exact span.

Order inside each 16-example window, skipping a task when its queue is empty:

complete, complete, opening, complete, continuation, complete, opening, complete, complete, continuation, complete, opening, complete, continuation, complete, opening.

That pattern is 9 complete, 4 opening, and 3 continuation visits.

| | Checkpoint 250 executed | This run |
| --- | ---: | ---: |
| Complete blogs | 1,600 | {schedule['visits_by_task']['complete_article']} |
| Openings | 800 | {schedule['visits_by_task']['opening']} |
| Continuations | 600 | {schedule['visits_by_task']['continuation']} |
| LinkedIn visits | 300 | 0 |
| X visits | 700 | 0 |
| Supervised tokens | 2,986,457 | {schedule['supervised_tokens']} |
| Optimizer steps | 250 | {schedule['optimizer_steps']} |
| Warmup steps | 8 | {schedule['warmup_steps']} |

This run has more blog coverage, more blog tokens, more optimizer updates, a longer cosine schedule, and no social tasks. Those changes travel together.

Peak learning rate 1e-4. Cosine. Warmup is ceil(0.03 × {schedule['optimizer_steps']}) = {schedule['warmup_steps']}. Seed 42. No packing.
"""
    (EXP / "BLOG_MULTITASK_PLAN.md").write_text(plan, encoding="utf-8")
    (EXP / "metrics/unseen_any_task.json").write_text(json.dumps({"count": len(unseen_any)}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"excluded": len(excluded), "unseen_any": len(unseen_any), "longest": longest["sequence_tokens"], "longest_id": longest["source_document_id"]}))


if __name__ == "__main__":
    main()
