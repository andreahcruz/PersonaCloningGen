import json
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
scored = [json.loads(line) for line in (EXP / "metrics/scored.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
want = {"development:06", "development:08", "development:11", "development:22"}
for row in scored:
    if row["prompt_id"] in want and ((row["phase"] == "panel" and row["config"] == "A") or row["phase"] == "second_seed"):
        print(row["phase"], row["prompt_id"], row["stop_reason"], row["generated_tokens"], row["words"],
              round(row["full_style"], 3), round(row["perspective"], 3), row["high_confidence_incomplete"], round(row["seconds"], 1))
