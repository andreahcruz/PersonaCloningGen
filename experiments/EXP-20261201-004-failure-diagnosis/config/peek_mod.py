import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import style_distance

profiles = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
style = profiles["train_blog_excluding_panel"]["style"]
rows = [json.loads(line) for line in Path("experiments/EXP-20261201-004-failure-diagnosis/raw/runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
wanted_settings = {"edit-pass2", "persona-system", "from-plan", "forced-first-sentence", "shorten", "sample-1.0", "ladder"}
for row in rows:
    if row.get("setting") not in wanted_settings:
        continue
    if row["key"] not in {"blog-fact", "blog-plain", "x-topic"}:
        continue
    if row["adapter"] not in {"base", "pass2"}:
        continue
    if row["key"] == "blog-plain" or row.get("setting") != "ladder":
        text = row["answer"]
        distance = round(style_distance(text, style), 3) if row["key"] != "x-topic" else None
        print("---", row["adapter"], row["key"], row["setting"], "chars", len(text), "style", distance)
        print(text[:550].replace("\n", " / "))
        print()
