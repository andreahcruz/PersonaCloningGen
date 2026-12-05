"""Run bounded repair on the already audited cases. Resume by source id."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import decide  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
CASES = json.loads((OUT / "config" / "known_cases.json").read_text(encoding="utf-8"))
PACKETS = ROOT / "experiments/EXP-20261115-005-topic-verification/raw/fresh_verified_packets.jsonl"
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
RESULT = OUT / "raw" / "known_case_outcomes.jsonl"


def load_packets() -> dict:
    found = {}
    for line in PACKETS.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            found[row.get("pilot_id")] = row
    return found


def load_admitted() -> dict:
    found = {}
    for line in ADMITTED.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            found[row["id"]] = row
    return found


def score(case: dict, outcome: dict) -> str:
    same = outcome.get("final_topic") == outcome.get("original_topic")
    decision = outcome["final_decision"]
    if case["audit"] == "bad_content":
        return "correct_reject" if decision == "AUTO_REJECT" else "false_accept" if decision == "AUTO_ACCEPT" else "abstained_content"
    if case["audit"] == "bad_topic":
        if decision == "AUTO_ACCEPT" and same:
            return "false_accept"
        if decision == "AUTO_ACCEPT":
            return "repaired_unchecked"
        if decision == "AUTO_REJECT":
            return "correct_reject"
        return "abstained"
    if decision == "AUTO_ACCEPT" and same:
        return "retained"
    if decision == "AUTO_ACCEPT":
        return "replaced_unchecked"
    if decision == "AUTO_REJECT":
        return "false_reject"
    return "not_retained"


def main() -> None:
    packets = load_packets()
    admitted = load_admitted()
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if RESULT.exists():
        for line in RESULT.open(encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["source_document_id"])
    with RESULT.open("a", encoding="utf-8") as handle:
        for case in CASES:
            packet = packets.get(case.get("pilot_id"))
            source_id = case.get("source_document_id") or packet["source_document_id"]
            if source_id in done:
                continue
            source = admitted[source_id]
            topic = case.get("topic") or (packet or {}).get("topic")
            outcome = decide(source["body"], topic, source)
            record = {
                "source_document_id": source_id,
                "pilot_id": case.get("pilot_id"),
                "audit": case["audit"],
                "kind": case["kind"],
                "audit_note": case["note"],
                "original_topic": topic,
                "prior_verifier_decision": (packet or {}).get("verifier_decision"),
                **outcome,
            }
            record["score"] = score(case, record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(source_id, record["score"], record["final_decision"], record["repair_count"], record["final_topic"], flush=True)
    print("known-done", flush=True)


if __name__ == "__main__":
    main()
