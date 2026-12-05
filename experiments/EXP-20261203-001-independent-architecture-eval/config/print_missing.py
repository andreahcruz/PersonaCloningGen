import json
from pathlib import Path
p = json.loads(Path("experiments/EXP-20261203-001-independent-architecture-eval/metrics/cell_reconciliation.json").read_text(encoding="utf-8"))
print(p.keys())
by = p.get("by_arm") or p.get("counts") or {}
print(json.dumps(by, indent=2)[:4000])
print("status", p.get("status_counts") or p.get("counts_by_status"))
