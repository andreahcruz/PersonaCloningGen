"""Count the checkpoint-250 visits and the unlabeled social pool. Does not label or train."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
CLASSES = ROOT / "experiments/EXP-20261115-004-social-label-readiness/raw/train_social_classes.jsonl"
JOURNAL = ROOT / "experiments/EXP-20261116-003-expanded-topic-sft/raw/label_journal.jsonl"
KNOWN = {"blog:2126", "blog:2998", "blog:2409", "blog:3055", "blog:3356"}
ELIGIBLE = {"original_argument", "short_observation", "authentic_question", "personal_anecdote"}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def roundup(row: dict) -> bool:
    if row["id"] in KNOWN:
        return True
    title = (row.get("title") or "").lower()
    return "session" in title and ("top 10" in title or "most popular" in title)


def main() -> None:
    admitted = {row["id"]: row for row in read_jsonl(ADMITTED)}
    families: dict[str, set[str]] = {}
    for row in admitted.values():
        families.setdefault(row["group_id"], set()).add(row["split"])
    visits = list(read_jsonl(EXEC))
    tasks = Counter(row["task"] for row in visits)
    sources = Counter(row["source"] for row in visits)
    roundup_visits = [row["id"] for row in visits if roundup(admitted[row["source_document_id"]])]
    social_ids = {row["source_document_id"] for row in visits if row["source"] in {"x", "linkedin"}}
    classes = {row["id"]: row for row in read_jsonl(CLASSES)}
    journal = {row["source_document_id"]: row for row in read_jsonl(JOURNAL)}
    eligible = []
    for source_id, cls in classes.items():
        if cls.get("content_class") not in ELIGIBLE or cls.get("split") != "train":
            continue
        body = admitted.get(source_id)
        if body is None or body.get("split") != "train":
            continue
        eligible.append(source_id)
    unlabeled = [source_id for source_id in eligible if source_id not in journal]
    cross = [source_id for source_id in unlabeled if families[admitted[source_id]["group_id"]] - {"train"}]
    decisions = Counter(row["decision"] for row in journal.values())
    payload = {
        "checkpoint_250_visits": len(visits),
        "visits_by_task": dict(tasks),
        "visits_by_source": dict(sources),
        "unique_social_in_checkpoint_250": len(social_ids),
        "session_roundup_visits_in_checkpoint_250": roundup_visits,
        "eligible_social": len(eligible),
        "journal_rows": len(journal),
        "journal_decisions": dict(decisions),
        "eligible_without_journal": len(unlabeled),
        "unlabeled_by_class": dict(Counter(classes[source_id]["content_class"] for source_id in unlabeled)),
        "unlabeled_cross_split": len(cross),
    }
    EXP.joinpath("metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "census.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
