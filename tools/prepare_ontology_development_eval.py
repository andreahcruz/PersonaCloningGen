"""Freeze Kevin's 24 questions as a five-method DEVELOPMENT comparison set.

The original questions identify train-source articles but have no reviewed
reference answers. This file does not invent answer keys or human judgments.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def prepare(source: Path, out: Path):
    if out.exists():
        raise ValueError("Development dataset already exists")
    rows = json.loads(source.read_text(encoding="utf-8"))
    if len(rows) != 24 or len({row["id"] for row in rows}) != 24:
        raise ValueError("Expected 24 distinct frozen development questions")
    if any(row.get("split") != "train" or not row.get("evidence_available") for row in rows):
        raise ValueError("All development questions need verified train-source evidence")
    questions = [{"id": row["id"], "format": "blog_draft", "topic": row["question"],
                  "answerability": "source_evidence_available", "source_url": row["source_url"],
                  "source_output_sha256": row["source_output_sha256"],
                  "topic_area": row.get("topic_area"), "review_focus": row.get("review_focus"),
                  "reference_review": {"status": "not_available", "answer": None},
                  "ontology_coverage": "not_preflighted"} for row in rows]
    payload = {"version": "ontology-dev-comparison.v1", "created_at": datetime.now(timezone.utc).isoformat(),
               "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "scope": "development only; source articles overlap training and retrieval",
               "limitations": ["No human-reviewed reference answers are present.",
                               "Source evidence available does not imply ontology claim coverage.",
                               "Accuracy and faithfulness need separate adjudication; do not infer them from completion."],
               "questions": questions}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.source, args.out)
    print(json.dumps({"questions": len(result["questions"]), "scope": result["scope"]}))
