import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import style_distance

profiles = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
style = profiles["train_blog_excluding_panel"]["style"]
rows = [json.loads(line) for line in (ROOT / "experiments/EXP-20261201-005-joint-curriculum/raw/scale.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    if row["key"] != "blog":
        continue
    print(row["scale"], round(style_distance(row["answer"], style), 3))
reals = [json.loads(line) for line in (ROOT / "experiments/EXP-20261201-005-joint-curriculum/raw/joint.jsonl").read_text(encoding="utf-8").splitlines() if '"kind": "realization"' in line]
print("realization", len(reals), "with_dollar", sum(1 for row in reals if any("$" in item for item in row["required"])))
