"""Print the audited posts used to design repair checks. Read-only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
packets = ROOT / "experiments/EXP-20261115-005-topic-verification/raw/fresh_verified_packets.jsonl"
want = {
    "v5-linkedin-047", "v5-linkedin-054", "v5-linkedin-018", "v5-linkedin-021",
    "v5-x-094", "v5-x-107", "v5-x-109", "v5-x-099",
    "v5-linkedin-024", "v5-linkedin-049", "v5-linkedin-067", "v5-x-111", "v5-x-137",
    "v5-linkedin-010", "v5-x-083", "v5-linkedin-022", "v5-x-095",
}
for line in packets.open(encoding="utf-8"):
    row = json.loads(line)
    if row.get("pilot_id") in want:
        print("=" * 20)
        print(row["pilot_id"], row["source_document_id"], row.get("content_class"), row.get("verifier_decision"))
        print("TOPIC:", row.get("topic"))
        print(row.get("body", "")[:700])
        print()
