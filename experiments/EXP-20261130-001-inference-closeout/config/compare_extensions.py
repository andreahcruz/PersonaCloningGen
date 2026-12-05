import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance,
)
blogs = load_reference_texts(40)["blog"]
style = reference_profile(blogs, STYLE_FEATURE_NAMES)
perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
want = {"development:08", "development:13", "development:23"}
for line in (ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("arm") == "multitask_pass2" and row["prompt_id"] in want:
        answer = row.get("answer") or ""
        print(row["prompt_id"], "historical", row["generated_tokens"], len(answer.split()),
              round(style_distance(answer, style), 4), round(style_distance(answer, perspective), 4))
