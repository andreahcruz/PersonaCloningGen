"""Compact counts for the known-case outcomes."""
import json
from collections import Counter
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "raw" / "known_case_outcomes.jsonl"
rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
print("n", len(rows))
print("score", dict(Counter(row["score"] for row in rows)))
print("decision", dict(Counter(row["final_decision"] for row in rows)))
print("repairs", dict(Counter(row["repair_count"] for row in rows)))
print("calls", sum(row["model_calls"] for row in rows), "ms", sum(row["elapsed_ms"] for row in rows))
for row in rows:
    if row["score"] not in {"retained", "correct_reject"}:
        reasons = row["attempts"][0]["stage_reasons"]
        print(row["source_document_id"], row["score"], row["repair_count"], reasons, "->", row["final_topic"])
