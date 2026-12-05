import json
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "PAIRED_GENERATIONS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for stratum in ("dear_saastr", "conventional"):
    for arm in ("checkpoint_250", "all_blog"):
        items = [row for row in rows if row["stratum"] == stratum and row["arm"] == arm]
        dear = sum(row["answer"].lstrip().lower().startswith("dear saastr") for row in items)
        print(stratum, arm, "dear_open", dear, "of", len(items))
