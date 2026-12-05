import json
from pathlib import Path
path = Path(__file__).resolve().parents[1] / "raw" / "fresh_v4_packets.jsonl"
rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
print("n", len(rows))
for row in rows:
    body = " ".join(row["body"].split())
    print("---")
    print(row["pilot_id"], row["content_class"], "style", row["style_eligible"], "topic_ok", row["topic_eligible"], "accept", row["topic_accept"], "rule", row.get("abstain_rule"))
    print("TOPIC:", row.get("topic"))
    print("BODY:", body[:700])
