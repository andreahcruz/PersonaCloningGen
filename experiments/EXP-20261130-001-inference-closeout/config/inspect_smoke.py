import json
from pathlib import Path
rows = [json.loads(line) for line in (Path(__file__).resolve().parents[1] / "raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if row.get("phase") != "smoke":
        continue
    words = (row.get("answer") or "").split()
    print("---", row["prompt_id"], row["kind"], row["stop_reason"], row["generated_tokens"], row["prompt_tokens"])
    print("HEAD:", " ".join(words[:40]))
    print("TAIL:", " ".join(words[-25:]))
