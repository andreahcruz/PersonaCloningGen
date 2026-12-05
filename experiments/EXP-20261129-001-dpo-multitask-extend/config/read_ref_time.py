import json
from pathlib import Path
path = Path("experiments/EXP-20261128-001-dpo-cp250-multitask/metrics/references.json")
data = json.loads(path.read_text(encoding="utf-8"))
print(data.get("__seconds__"), data.get("__init_gap_first8__"), "keys", len(data))
