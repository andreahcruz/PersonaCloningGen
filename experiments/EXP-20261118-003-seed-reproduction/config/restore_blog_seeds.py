"""Keep the blog development seeds that already produced checkpoint-250 drafts."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SAMPLE = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_VALIDATION_SAMPLE.jsonl"
FROZEN = EXP / "FROZEN_EVAL_PROMPTS.jsonl"
seeds = {json.loads(line)["prompt_id"]: json.loads(line)["seed"] for line in SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()}
rows = [json.loads(line) for line in FROZEN.read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if row["medium"] == "blog":
        row["seed"] = seeds[row["prompt_id"]]
FROZEN.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
print("blog seeds restored", sum(row["medium"] == "blog" for row in rows))
