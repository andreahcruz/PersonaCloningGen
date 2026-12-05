"""Record ontology retrieval-only outcomes for the frozen 30-topic gold set.

Gold references are never passed to retrieval or the writer. The report is an
evidence-availability diagnostic, not answer correctness or faithfulness.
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


def run(release: Path, questions_path: Path, gold_source: Path, out: Path, chroma_port: int) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite a held-out evaluation record")
    prepared = json.loads(questions_path.read_text(encoding="utf-8"))
    questions = prepared["questions"]
    if len(questions) != 30 or len({row["id"] for row in questions}) != 30:
        raise ValueError("Expected 30 distinct gold topics")
    source_hash = hashlib.sha256(gold_source.read_bytes()).hexdigest()
    if prepared.get("source_sha256") != source_hash:
        raise ValueError("Prepared gold questions do not match the frozen source file")
    os.environ.update({
        "ONTOLOGY_RAG_ENABLED": "true",
        "ONTOLOGY_DB_PATH": str(release / "published-evidence.duckdb"),
        "ONTOLOGY_MAPPING_PATH": str(release / "chroma-v2-mapping.json"),
        "ONTOLOGY_RELEASE_PATH": str(release / "release-contract.json"),
        "ONTOLOGY_CHROMA_HOST": "127.0.0.1",
        "ONTOLOGY_CHROMA_PORT": str(chroma_port),
        "OLLAMA_BASE": "http://127.0.0.1:11434",
    })
    from backend.main import ollama_embed, ontology_retriever

    status = ontology_retriever.status()
    if not status.available:
        raise RuntimeError(status.detail)
    rows = []
    for question in questions:
        try:
            embedding = ollama_embed(question["topic"], "http://127.0.0.1:11434", "nomic-embed-text")
            pack = ontology_retriever.retrieve(embedding)
            rows.append({"id": question["id"], "format": question["format"], "topic": question["topic"],
                         "status": "evidence_found" if pack["claims"] else "insufficient_evidence",
                         "claim_ids": [item["assertion_id"] for item in pack["claims"]],
                         "retrieval_latency_ms": pack["retrieval_latency_ms"]})
        except Exception as error:
            rows.append({"id": question["id"], "format": question["format"], "topic": question["topic"],
                         "status": "error", "error": str(error)})
    result = {
        "version": "ontology-gold-retrieval.v1",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "scope": "held-out 30 gold topics; retrieval only; no writer or correctness judgment",
        "release_id": json.loads((release / "release-contract.json").read_text())["release_id"],
        "release_contract_sha256": hashlib.sha256((release / "release-contract.json").read_bytes()).hexdigest(),
        "questions_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
        "gold_source_sha256": source_hash,
        "gold_fields_used": ["topic", "format", "id"],
        "gold_fields_not_used": ["gold_reference", "expected_facts", "rubric_must_haves"],
        "total": len(rows),
        "evidence_found": sum(row["status"] == "evidence_found" for row in rows),
        "insufficient_evidence": sum(row["status"] == "insufficient_evidence" for row in rows),
        "errors": sum(row["status"] == "error" for row in rows),
        "rows": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--gold-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chroma-port", type=int, default=8100)
    args = parser.parse_args()
    report = run(args.release.resolve(), args.questions.resolve(), args.gold_source.resolve(),
                 args.out.resolve(), args.chroma_port)
    print(json.dumps({key: report[key] for key in ("release_id", "total", "evidence_found",
                                                      "insufficient_evidence", "errors")}))
