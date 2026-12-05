import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eval_tools.bootstrap_ci import summarize_paired

root = Path("experiments/EXP-20261115-001-complete-document-sft")
fixed = json.loads((root / "metrics/fixed_length.json").read_text(encoding="utf-8"))
rows = [json.loads(line) for line in (root / "metrics/frozen_rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
prior = [json.loads(line) for line in Path("experiments/EXP-20261114-004-architecture-panel/metrics/rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
prior = [row for row in prior if row.get("arm") == "B"]

def mean(values):
    kept = [value for value in values if isinstance(value, (int, float))]
    return (round(sum(kept) / len(kept), 4), len(kept)) if kept else (None, 0)

def dist(row):
    return (row.get("persona_style") or {}).get("distance")

print("style", mean(dist(row) for row in rows if row["medium"] != "talk"))
print("prior style", mean(dist(row) for row in prior if row["medium"] != "talk"))
print("writing", mean((row.get("writing_quality") or {}).get("mean") for row in rows))
diffs, clusters = [], []
for key, item in fixed["design_a"].items():
    old = fixed["checkpoint_250"].get(key)
    if not old or item.get("style_distance_fixed") is None or old.get("style_distance_fixed") is None:
        continue
    diffs.append(item["style_distance_fixed"] - old["style_distance_fixed"])
    clusters.append(key.split("|")[0])
print("fixed", len(diffs), summarize_paired(diffs, clusters, n_boot=2000, seed=42))
print("fixed scored", sum(item.get("status") == "scored" for item in fixed["design_a"].values()), sum(item.get("status") == "scored" for item in fixed["checkpoint_250"].values()))
