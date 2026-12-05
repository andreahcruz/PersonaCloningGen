"""Counts and a compact audit sheet. Does not change labels."""
import collections
import json
from pathlib import Path

out = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (out / "raw" / "fresh_verified_packets.jsonl").open(encoding="utf-8") if line.strip()]
print("n", len(rows))
by = collections.Counter()
for row in rows:
    decision = row.get("verifier_decision") or "no_topic"
    by[(row["source"], decision)] += 1
for key, count in sorted(by.items()):
    print(key, count)
accepts = [row for row in rows if row.get("verifier_decision") == "ACCEPT"]
print("accepts", len(accepts))
sheet = out / "raw" / "audit_sheet.txt"
with sheet.open("w", encoding="utf-8") as handle:
    for row in rows:
        if row.get("verifier_decision") not in {"ACCEPT", "REJECT", "NEEDS_HUMAN_REVIEW"}:
            continue
        body = " ".join(row["body"].split())
        handle.write(f"--- {row['pilot_id']} {row['source']} {row['verifier_decision']} {row.get('verifier_reasons')}\n")
        handle.write(f"TOPIC: {row.get('topic')}\n")
        handle.write(f"BODY: {body[:420]}\n")
print("sheet", sheet, "lines", sum(1 for _ in sheet.open(encoding='utf-8')))
