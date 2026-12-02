"""Bind a frozen question set to pre-generation ontology evidence status.

This never removes questions or puts rubric/reference fields into prompts.
It is a new versioned dataset for reporting a predeclared supported subset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def attach(dataset: Path, coverage: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite an evaluation dataset")
    source = json.loads(dataset.read_text(encoding="utf-8"))
    measured = json.loads(coverage.read_text(encoding="utf-8"))
    source_sha = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if measured["questions_sha256"] != source_sha:
        raise ValueError("Coverage was measured on a different question file")
    questions = source["questions"]
    rows = measured["rows"]
    if len(rows) != len(questions) or {row["id"] for row in rows} != {q["id"] for q in questions}:
        raise ValueError("Coverage must include every question exactly once")
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate coverage rows")
    frozen = []
    for question in questions:
        row = by_id[question["id"]]
        if row["format"] != question["format"] or row["topic"] != question["topic"]:
            raise ValueError("Coverage row changed a question brief")
        status = row["status"]
        if status not in {"covered", "insufficient_evidence", "error"}:
            raise ValueError("Unknown coverage status")
        frozen.append({**question, "ontology_coverage": (
            "sufficient" if status == "covered" else "insufficient" if status == "insufficient_evidence" else "error"
        ), "ontology_coverage_claim_ids": row.get("assertion_ids", []),
            "ontology_coverage_release_id": measured["release_id"]})
    payload = {**source, "version": "ontology-coverage-bound-questions.v1",
               "source_dataset_sha256": source_sha,
               "coverage_sha256": hashlib.sha256(coverage.read_bytes()).hexdigest(),
               "coverage_release_id": measured["release_id"],
               "coverage_scope": "pre-generation retrieval; supported subset fixed before draft scoring",
               "questions": frozen}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = attach(args.dataset, args.coverage, args.out)
    print(json.dumps({"questions": len(result["questions"]),
                      "supported": sum(q["ontology_coverage"] == "sufficient" for q in result["questions"])}))
