"""Measure real v2 retrieval/eligibility coverage on Kevin's frozen 24 questions.

This is a development diagnostic, not answer accuracy or five-arm evaluation.
It makes no generation calls and retains every insufficient question.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chroma-port", type=int, default=8100)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Refusing to overwrite a development coverage record")
    release = args.release.resolve()
    questions_path = args.questions.resolve()
    questions = json.loads(questions_path.read_text(encoding="utf-8"))["questions"]
    if len(questions) != 24 or len({row["id"] for row in questions}) != 24:
        raise ValueError("Expected Kevin's 24 distinct frozen questions")
    os.environ.update({
        "ONTOLOGY_RAG_ENABLED": "true",
        "ONTOLOGY_DB_PATH": str(release / "published-evidence.duckdb"),
        "ONTOLOGY_MAPPING_PATH": str(release / "chroma-v2-mapping.json"),
        "ONTOLOGY_RELEASE_PATH": str(release / "release-contract.json"),
        "ONTOLOGY_CHROMA_HOST": "127.0.0.1",
        "ONTOLOGY_CHROMA_PORT": str(args.chroma_port),
        "OLLAMA_BASE": "http://127.0.0.1:11434",
    })
    from backend.main import ollama_embed, ontology_retriever, required_ontology_claims
    from backend.ontology_relevance import screen_relevance

    status = ontology_retriever.status()
    if not status.available:
        raise RuntimeError(status.detail)
    rows = []
    for question in questions:
        try:
            embedding = ollama_embed(question["topic"], "http://127.0.0.1:11434", "nomic-embed-text")
            pack = ontology_retriever.retrieve(
                embedding, topic=question["topic"],
                relevance_checker=lambda topic, claims: screen_relevance(
                    topic, claims, base_url="http://127.0.0.1:11434", model="llama3.1:8b"),
            )
            n = len(pack["claims"])
            rows.append({"id": question["id"], "topic": question["topic"], "format": question["format"],
                         "status": "covered" if n >= required_ontology_claims(question["format"]) else "insufficient_evidence",
                         "retrieved_claims": n, "required_claims": required_ontology_claims(question["format"]),
                         "assertion_ids": [item["assertion_id"] for item in pack["claims"]],
                         "exclusions": pack["exclusions"],
                         "topic_relevance": pack.get("topic_relevance"),
                         "retrieval_latency_ms": pack["retrieval_latency_ms"]})
        except Exception as error:
            rows.append({"id": question["id"], "topic": question["topic"], "format": question["format"],
                         "status": "error", "error": str(error)})
    result = {"version": "ontology-development-coverage.v2", "run_at": datetime.now(timezone.utc).isoformat(),
              "scope": "Kevin 24 development questions; retrieval/eligibility/topic-fit only; no writer or accuracy judgment",
              "release_id": json.loads((release / "release-contract.json").read_text())["release_id"],
              "questions_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
              "total": len(rows), "covered": sum(row["status"] == "covered" for row in rows),
              "any_eligible_evidence": sum(row.get("retrieved_claims", 0) > 0 for row in rows),
              "insufficient_evidence": sum(row["status"] == "insufficient_evidence" for row in rows),
              "errors": sum(row["status"] == "error" for row in rows), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("release_id", "total", "any_eligible_evidence", "covered", "insufficient_evidence", "errors")}))
    return 0 if not result["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
