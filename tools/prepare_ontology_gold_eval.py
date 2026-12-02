"""Freeze the unchanged 30-topic gold file for an API comparison.

The gold reference prose is not a human-reviewed evidence/citation key. Keep
those dimensions unjudged until a separate evidence-grounded audit exists.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


HISTORICAL_CRLF_SHA256 = "d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e"


def prepare(source: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Gold evaluation dataset already exists")
    raw = source.read_bytes()
    historical_bytes = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    historical_hash = hashlib.sha256(historical_bytes).hexdigest()
    if historical_hash != HISTORICAL_CRLF_SHA256:
        raise ValueError("Gold file differs from the historical frozen 30-topic content")
    lines = source.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    if len(rows) != 30 or len({row["id"] for row in rows}) != 30:
        raise ValueError("Expected the unchanged 30-topic gold set")
    questions = []
    for row in rows:
        if not all(row.get(key) for key in ("format", "topic", "gold_reference", "expected_facts")):
            raise ValueError("Gold item has incomplete reference data")
        questions.append({
            "id": row["id"], "format": row["format"], "topic": row["topic"],
            "audience": row.get("audience", ""), "goal": row.get("goal", ""),
            "cta": row.get("cta", "none"), "k": row.get("k", 8),
            "answerability": "unknown", "ontology_coverage": "not_preflighted",
            "reference_review": {"status": "provided_not_evidence_adjudicated",
                                 "answer": row["gold_reference"], "expected_facts": row["expected_facts"],
                                 "rubric_must_haves": row.get("rubric_must_haves", [])},
        })
    payload = {
        "version": "ontology-gold-comparison.v1", "created_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "historical_crlf_sha256": historical_hash,
        "scope": "unchanged 30-topic gold set; identical API briefs per topic",
        "limitations": ["Reference prose is not a verified source-span answer key.",
                        "Correctness, faithfulness, and citation accuracy need separate adjudication.",
                        "Ontology claim coverage may be much smaller than the frozen train-only index."],
        "questions": questions,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"questions": len(prepare(args.source, args.out)["questions"])}))
