"""Summarize the 250-row automated decisions and correct style flags."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
PATH = OUT / "raw" / "batch_outcomes.jsonl"
KNOWN = OUT / "raw" / "known_case_outcomes.jsonl"


def content_reject(row: dict) -> bool:
    first = row["attempts"][0]
    return first.get("route") == "reject" and not first.get("called_model")


def main() -> None:
    rows = [json.loads(line) for line in PATH.open(encoding="utf-8") if line.strip()]
    for row in rows:
        row["style_suitable"] = bool(row["style_eligible"]) and not content_reject(row)
        row["topic_suitable"] = row["final_decision"] == "AUTO_ACCEPT"
        row["human_approved"] = False
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    PATH.write_text(text, encoding="utf-8", newline="\n")

    def bucket(row: dict) -> str:
        if row["final_decision"] == "ABSTAIN_UNCERTAIN":
            return "abstain"
        if row["final_decision"] == "AUTO_REJECT" and content_reject(row):
            return "content_reject"
        if row["final_decision"] == "AUTO_REJECT":
            return "topic_reject"
        return "accept"

    summary = {
        "rows": len(rows),
        "decision": dict(Counter(row["final_decision"] for row in rows)),
        "bucket": dict(Counter(bucket(row) for row in rows)),
        "repairs": dict(Counter(row["repair_count"] for row in rows)),
        "model_calls": sum(row["model_calls"] for row in rows),
        "elapsed_ms": sum(row["elapsed_ms"] for row in rows),
        "platforms": {},
    }
    for platform in ("linkedin", "x"):
        subset = [row for row in rows if row["platform"] == platform]
        accepted = [row for row in subset if row["final_decision"] == "AUTO_ACCEPT"]
        summary["platforms"][platform] = {
            "rows": len(subset),
            "decision": dict(Counter(row["final_decision"] for row in subset)),
            "bucket": dict(Counter(bucket(row) for row in subset)),
            "accepted": len(accepted),
            "accepted_tokens": sum(row["supervised_tokens"] for row in accepted),
            "accepted_class": dict(Counter(row["content_class"] for row in accepted)),
            "accepted_unchanged": sum(row["final_topic"] == row["original_topic"] for row in accepted),
            "accepted_repaired": sum(row["final_topic"] != row["original_topic"] for row in accepted),
        }
    accepted = [row for row in rows if row["final_decision"] == "AUTO_ACCEPT"]
    summary["accepted_tokens"] = sum(row["supervised_tokens"] for row in accepted)
    summary["examples"] = {
        name: [
            {
                "review_id": row["review_id"],
                "source_document_id": row["source_document_id"],
                "original_topic": row["original_topic"],
                "final_topic": row["final_topic"],
                "reasons": row["attempts"][0]["stage_reasons"],
            }
            for row in rows
            if bucket(row) == name
        ][:8]
        for name in ("accept", "content_reject", "topic_reject", "abstain")
    }
    (OUT / "metrics").mkdir(exist_ok=True)
    (OUT / "metrics" / "batch_decisions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if KNOWN.exists():
        known = [json.loads(line) for line in KNOWN.open(encoding="utf-8") if line.strip()]
        for row in known:
            row["style_suitable"] = bool(row["style_eligible"]) and not content_reject(row)
            row["topic_suitable"] = row["final_decision"] == "AUTO_ACCEPT"
            row["human_approved"] = False
        KNOWN.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in known), encoding="utf-8", newline="\n")
    print(json.dumps({key: summary[key] for key in summary if key != "examples"}, indent=2))


if __name__ == "__main__":
    main()
