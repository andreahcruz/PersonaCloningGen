import json
from pathlib import Path
rows = [json.loads(line) for line in Path("experiments/EXP-20261127-002-dpo-controlled-termination/raw/pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    print(row["category"], row["id"], "chosen", row["chosen_completion_tokens"], "rejected", row["rejected_completion_tokens"], "ratio", row["length_ratio"], "marker", row.get("marker"))
    print("  rejected tail:", row["rejected"][-180:].replace("\n", " "))
    print("  chosen tail:", row["chosen"][-120:].replace("\n", " "))
