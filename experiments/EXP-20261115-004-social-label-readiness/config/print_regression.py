import json
from pathlib import Path
path = Path(__file__).resolve().parents[1] / "raw" / "regression_packets.jsonl"
for line in path.open(encoding="utf-8"):
    row = json.loads(line)
    raw = row.get("raw_label") or {}
    print(row["pilot_id"], "|", row.get("abstain_rule"), "| raw topic:", raw.get("topic"), "| abstain:", raw.get("abstain"), "| risks:", raw.get("risks"), "| ambiguity:", raw.get("ambiguity"))
