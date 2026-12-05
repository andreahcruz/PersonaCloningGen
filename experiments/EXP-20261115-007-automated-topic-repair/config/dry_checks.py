"""Show deterministic flags for the known cases. Does not call a model."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deterministic import content_reasons, topic_reasons  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
cases = json.loads((Path(__file__).resolve().parents[1] / "config" / "known_cases.json").read_text(encoding="utf-8"))
packets = {}
for line in (ROOT / "experiments/EXP-20261115-005-topic-verification/raw/fresh_verified_packets.jsonl").open(encoding="utf-8"):
    if line.strip():
        row = json.loads(line)
        packets[row["pilot_id"]] = row
admitted = {}
for line in (ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl").open(encoding="utf-8"):
    if line.strip():
        row = json.loads(line)
        admitted[row["id"]] = row
for case in cases:
    packet = packets.get(case.get("pilot_id"))
    source_id = case.get("source_document_id") or packet["source_document_id"]
    body = admitted[source_id]["body"]
    topic = case.get("topic") or (packet or {}).get("topic") or ""
    print(source_id, case["audit"], content_reasons(body), topic_reasons(topic, body), "|", topic)
