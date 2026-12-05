"""Re-decide the 250 review candidates. Resume by review id. Does not edit that batch."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import decide  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parents[2] / "EXP-20261115-006-social-review-batch" / "review_candidates.jsonl"
RESULT = OUT / "raw" / "batch_outcomes.jsonl"


def main() -> None:
    rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8") if line.strip()]
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if RESULT.exists():
        for line in RESULT.open(encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["review_id"])
    with RESULT.open("a", encoding="utf-8") as handle:
        for row in rows:
            if row["review_id"] in done:
                continue
            outcome = decide(row["body"], row.get("topic") or "", row)
            record = {
                "review_id": row["review_id"],
                "source_document_id": row["source_document_id"],
                "group_id": row["group_id"],
                "split": row["split"],
                "platform": row["platform"],
                "origin": row["origin"],
                "words": row["words"],
                "supervised_tokens": row["supervised_tokens"],
                "original_topic": row.get("topic"),
                "prior_verifier_decision": row.get("verifier_decision"),
                "prior_verifier_reasons": row.get("verifier_reasons"),
                **outcome,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(row["review_id"], record["final_decision"], record["repair_count"], record["elapsed_ms"], flush=True)
    print("batch-done", flush=True)


if __name__ == "__main__":
    main()
