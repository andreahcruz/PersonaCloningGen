import json
from pathlib import Path
out = Path(r"experiments/EXP-20261114-005-authentic-writing-phase1/raw/pilot_rerun_packets.jsonl")
for line in out.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row["pilot_id"] == "x-070":
        print(row["abstain"], row.get("abstain_rule"), row.get("ambiguity"))
        print(row["body"])
        break
