"""Assemble the continuation mixture. Does not train and does not edit EXP-006."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
TOPICS = EXP / "raw/social_topics.jsonl"
DENSE = EXP / "raw/dense_pairs.jsonl"


def read_jsonl(path: Path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def main() -> None:
    rows = []
    for row in read_jsonl(JOINT):
        if row.get("kind") not in {"persona", "guided", "style"}:
            continue
        if row.get("medium") not in {"blog", "dear_saastr", "qa", "opening", "continuation", "x", "linkedin"}:
            continue
        rows.append({
            "id": row["id"],
            "kind": row["kind"],
            "medium": row["medium"],
            "task": row.get("task"),
            "group_id": row.get("group_id"),
            "source_document_id": row.get("source_document_id"),
            "messages": row["messages"],
            "output": row["output"],
            "context_origin": row.get("context_origin") or "none",
            "target_origin": "authentic",
        })
    for row in read_jsonl(TOPICS):
        article_messages = [{"role": "user", "content": row["instruction"]}]
        rows.append({
            "id": row["id"],
            "kind": "topic",
            "medium": row["medium"],
            "task": "complete_short",
            "group_id": row.get("group_id"),
            "source_document_id": row.get("source_document_id"),
            "messages": article_messages,
            "output": row["output"],
            "context_origin": "lexical_topic_anchor",
            "topic": row["topic"],
            "target_origin": "authentic",
        })
    for row in read_jsonl(DENSE):
        rows.append(row)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    destination = EXP / "raw/curriculum.jsonl"
    destination.write_text(payload, encoding="utf-8")
    report = {
        "rows": len(rows),
        "kinds": dict(Counter(row["kind"] for row in rows)),
        "media": dict(Counter(row.get("medium") for row in rows)),
        "topic_labels": dict(Counter(row.get("topic") for row in rows if row["kind"] == "topic")),
    }
    (EXP / "metrics/curriculum.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
