"""Reconcile review-label ids with the training records. Does not relabel posts."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXEC = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
REVIEW = ROOT / "experiments/EXP-20261115-006-social-review-batch/review_candidates.jsonl"
OUTCOMES = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/raw/batch_outcomes.jsonl"
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    frozen = set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
            frozen.add(str(row["group_id"]))
    admitted = {row["id"]: row for row in read_jsonl(ADMITTED)}
    execution = [
        row for row in read_jsonl(EXEC)
        if row.get("split") == "train" and row.get("task") == "complete_short" and row.get("source") in {"x", "linkedin"}
    ]
    exec_ids = {row["source_document_id"] for row in execution}
    reviews = list(read_jsonl(REVIEW))
    outcomes = list(read_jsonl(OUTCOMES))
    accepted = [row for row in outcomes if row.get("final_decision") == "AUTO_ACCEPT"]
    joint = [
        row for row in read_jsonl(JOINT)
        if row.get("kind") == "persona" and row.get("medium") in {"x", "linkedin"}
    ]
    joint_ids = {str(row.get("source_document_id")) for row in joint}

    def placement(rows: list[dict], field: str = "source_document_id") -> dict:
        found = Counter()
        for row in rows:
            source_id = str(row.get(field) or "")
            if source_id in joint_ids:
                found["in_joint_persona"] += 1
            elif source_id in exec_ids:
                found["in_execution_not_joint"] += 1
            elif source_id in admitted:
                item = admitted[source_id]
                if item.get("split") != "train":
                    found["admitted_not_train"] += 1
                elif str(item.get("group_id")) in frozen:
                    found["admitted_train_frozen_group"] += 1
                else:
                    found["admitted_train_outside_execution_sample"] += 1
            else:
                found["absent_from_admitted"] += 1
        return dict(found)

    report = {
        "id_scheme": "medium:source_line, for example x:19061. The same scheme is used by admitted documents, the execution file, the review batch, and the joint persona rows.",
        "when_labels_were_built": "EXP-20261115-006 sampled admitted train documents after EXP-20261111-010 had already selected its 700 X and 300 LinkedIn execution rows. The review batch did not sample that execution file.",
        "execution_complete_short": dict(Counter(row["source"] for row in execution)),
        "execution_ids_in_admitted": sum(row["source_document_id"] in admitted for row in execution),
        "joint_persona": dict(Counter(row["medium"] for row in joint)),
        "joint_ids_inside_execution": sum(source_id in exec_ids for source_id in joint_ids),
        "review_rows": len(reviews),
        "review_placement": placement(reviews),
        "review_by_platform": {
            platform: placement([row for row in reviews if row.get("platform") == platform])
            for platform in ("x", "linkedin")
        },
        "auto_accept": len(accepted),
        "auto_accept_placement": placement(accepted),
        "auto_accept_by_platform": {
            platform: placement([row for row in accepted if row.get("platform") == platform])
            for platform in ("x", "linkedin")
        },
        "outcome_rows_lack_source_file_and_hash": not any(row.get("source_sha256") or row.get("source_file") for row in outcomes),
        "reserved_group_ids_collected_only": len(frozen),
        "conclusion": "The one-X-row result was an identity-sample mismatch. Review labels mostly name other admitted train posts, not the posts in the joint curriculum. New labels have to be built from the joint source_document_id values.",
    }
    destination = EXP / "metrics"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "identity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
