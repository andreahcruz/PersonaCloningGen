import json
from pathlib import Path
path = Path(__file__).resolve().parents[1] / "raw" / "fresh_v4_packets.jsonl"
for line in path.open(encoding="utf-8"):
    row = json.loads(line)
    if row.get("abstain_rule") == "vague_topic":
        raw = row.get("raw_label") or {}
        print(row["pilot_id"], raw.get("topic"), raw.get("abstain"))
