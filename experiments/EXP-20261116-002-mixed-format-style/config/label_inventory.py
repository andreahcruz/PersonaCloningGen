"""Inventory existing social topic labels. Does not generate new labels."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
FRESH = ROOT / "experiments/EXP-20261115-005-topic-verification/FRESH_VERIFIED.jsonl"
BATCH = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/raw/batch_outcomes.jsonl"
KNOWN = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/raw/known_case_outcomes.jsonl"
AUDITED_FAILURES = {
    "v5-linkedin-047": "event listing",
    "v5-linkedin-054": "job advertisement",
    "v5-linkedin-018": "quotation plus session link",
    "v5-linkedin-021": "topic copies the post's instruction",
    "v5-x-094": "link pointer",
    "v5-x-107": "third-party quotation",
    "v5-x-109": "clip pointer",
    "v5-x-099": "topic copies the punch line",
}
CONTENT_REJECTS = {"job_ad", "event_schedule", "link_pointer", "promotion", "repost_or_quote", "ambiguous"}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    rows = {}

    def slot(source_id: str) -> dict:
        return rows.setdefault(source_id, {"source_document_id": source_id, "records": []})

    audited_suitable = []
    for row in read_jsonl(FRESH):
        if row.get("verifier_decision") != "ACCEPT":
            continue
        reason = AUDITED_FAILURES.get(row.get("pilot_id"))
        tier = "known_invalid" if reason else "audited_suitable"
        item = slot(row["source_document_id"])
        item["records"].append({
            "tier": tier,
            "provenance": "EXP-20261115-005 independent audit of verifier accepts",
            "pilot_id": row.get("pilot_id"),
            "topic": row.get("topic"),
            "reason": reason,
            "content_class": row.get("content_class"),
        })
        if tier == "audited_suitable":
            audited_suitable.append(row["source_document_id"])

    for row in read_jsonl(KNOWN):
        item = slot(row["source_document_id"])
        bad = row.get("audit") == "bad_topic" or row.get("topic_suitable") is False
        item["records"].append({
            "tier": "known_invalid" if bad else "audited_suitable",
            "provenance": "EXP-20261115-007 known-case audit",
            "topic": row.get("final_topic") or row.get("original_topic"),
            "original_topic": row.get("original_topic"),
            "final_decision": row.get("final_decision"),
            "audit": row.get("audit"),
            "content_class": row.get("content_class"),
        })

    for row in read_jsonl(BATCH):
        decision = row.get("final_decision")
        content = row.get("content_class")
        if content in CONTENT_REJECTS or decision == "AUTO_REJECT":
            tier = "known_invalid" if content in CONTENT_REJECTS else "rejected_or_uncertain"
        elif decision == "ABSTAIN_UNCERTAIN":
            tier = "rejected_or_uncertain"
        elif decision == "AUTO_ACCEPT" and row.get("repair_count", 0) == 0:
            tier = "auto_accept_original"
        elif decision == "AUTO_ACCEPT":
            tier = "auto_accept_unaudited_rewrite"
        else:
            tier = "rejected_or_uncertain"
        item = slot(row["source_document_id"])
        item["records"].append({
            "tier": tier,
            "provenance": "EXP-20261115-007 automated 250-row batch",
            "topic": row.get("final_topic") or row.get("original_topic"),
            "original_topic": row.get("original_topic"),
            "repair_count": row.get("repair_count"),
            "human_approved": row.get("human_approved"),
            "content_class": content,
        })

    priority = [
        "known_invalid",
        "audited_suitable",
        "auto_accept_original",
        "auto_accept_unaudited_rewrite",
        "rejected_or_uncertain",
    ]
    counts = Counter()
    candidate = []
    for source_id, item in rows.items():
        present = {record["tier"] for record in item["records"]}
        tier = next(name for name in priority if name in present)
        item["tier"] = tier
        counts[tier] += 1
        if tier in {"audited_suitable", "auto_accept_original", "auto_accept_unaudited_rewrite"}:
            topic = next(record.get("topic") for record in item["records"] if record["tier"] == tier and record.get("topic"))
            candidate.append({
                "source_document_id": source_id,
                "tier": tier,
                "topic": topic,
                "disclosed_noise": tier != "audited_suitable",
            })
    summary = {
        "documents": len(rows),
        "tiers": dict(counts),
        "audited_suitable_ids": len(set(audited_suitable)),
        "known_audit_failures": AUDITED_FAILURES,
        "precision_note": "95 of 103 audited accepts were suitable, about 92 percent. That rate is not proof that every unaudited accept is correct.",
        "candidate_policy": {
            "include": [
                "audited_suitable",
                "auto_accept_original",
                "auto_accept_unaudited_rewrite",
            ],
            "exclude": [
                "known_invalid",
                "rejected_or_uncertain",
                "job advertisements",
                "events",
                "link pointers",
                "promotions",
                "third-party quotations",
            ],
            "noise": "Original automatic accepts and unaudited rewrites carry the residual error the 92 percent audit did not identify. Known failures are removed. A neutral topic is kept when the author-written post addresses it.",
            "candidate_rows": len(candidate),
            "not_launched": "No topic-conditioned SFT and no new labeling run.",
        },
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "label_inventory.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (EXP / "config" / "label_candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in candidate:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (EXP / "config" / "label_tiers.jsonl").open("w", encoding="utf-8") as handle:
        for item in rows.values():
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(summary["tiers"], indent=2))
    print("candidates", len(candidate))


if __name__ == "__main__":
    main()
