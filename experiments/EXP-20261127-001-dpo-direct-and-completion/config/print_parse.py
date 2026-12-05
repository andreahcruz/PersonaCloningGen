import json
from pathlib import Path
rows = [json.loads(line) for line in Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/judgments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
print("rows", len(rows), "parse_fail", sum(not row.get("parse_ok", True) for row in rows))
