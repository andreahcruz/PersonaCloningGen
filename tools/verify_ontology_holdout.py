"""Freeze and check the prepared query-held-out references without approving them."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(prepared: Path, sources_path: Path, development_path: Path, out: Path):
    if out.exists():
        raise ValueError("Refusing to replace a frozen reference review")
    data = json.loads(prepared.read_text())
    sources = json.loads(sources_path.read_text())
    development = json.loads(development_path.read_text())
    questions = data["questions"]
    if len(questions) != 24 or len({row["id"] for row in questions}) != 24:
        raise ValueError("Expected 24 unique prepared holdout questions")
    if len({row["topic"].strip().casefold() for row in questions}) != 24:
        raise ValueError("Duplicate holdout topics")
    dev_prompts = {row["question"].strip().casefold() for row in development}
    if any(row["topic"].strip().casefold() in dev_prompts for row in questions):
        raise ValueError("A holdout question duplicates a development question")
    by_hash = {row["body_sha256"]: row for row in sources}
    evidence_count = 0
    for question in questions:
        if question["format"] not in {"blog_draft", "linkedin_post", "x_thread", "youtube_script"}:
            raise ValueError("Unsupported format in holdout")
        if question["reference_review"]["status"] != "pending":
            raise ValueError("Unexpected completed review in prepared artifact")
        facts = question.get("key_facts", [])
        if question["answerability"] == "answerable" and not facts:
            raise ValueError("Answerable question lacks reference evidence")
        if question["answerability"] == "unanswerable" and facts:
            raise ValueError("Unanswerable question has a reference answer")
        for fact in facts:
            if not fact.get("text") or not fact.get("evidence"):
                raise ValueError("Reference fact has no binding")
            for support in fact["evidence"]:
                source = by_hash.get(support["body_sha256"])
                if source is None or source["url"] != support["url"]:
                    raise ValueError(f"Reference source unavailable: {question['id']}")
                body = source["body"]
                if hashlib.sha256(body.encode()).hexdigest() != support["body_sha256"]:
                    raise ValueError(f"Reference source hash mismatch: {question['id']}")
                if body[support["start"]:support["end"]] != support["quote"]:
                    raise ValueError(f"Reference quote offsets mismatch: {question['id']}")
                evidence_count += 1
    out.mkdir(parents=True)
    shutil.copyfile(prepared, out / "prepared-questions.json")
    report = {"version": "ontology-query-holdout-preflight.v1",
              "created_at": datetime.now(timezone.utc).isoformat(),
              "prepared_sha256": digest(prepared), "sources_sha256": digest(sources_path),
              "development_sha256": digest(development_path),
              "questions": len(questions), "answerable": sum(q["answerability"] == "answerable" for q in questions),
              "unanswerable": sum(q["answerability"] == "unanswerable" for q in questions),
              "exact_evidence_bindings": evidence_count,
              "exact_development_question_duplicates": 0,
              "human_reference_reviews": 0,
              "status": "integrity_checked; reference meaning and answerability still require review",
              "limitation": "Query-held-out only; source topics and retrieval corpus overlap development and training data."}
    (out / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "sources", "development", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.prepared, args.sources, args.development, args.out), indent=2))
