import json
from pathlib import Path
data = json.loads(Path("experiments/EXP-20261127-004-dpo-sft-combined/metrics/recovered_comparisons.json").read_text(encoding="utf-8"))
for key, value in data["comparisons"].items():
    print(key, "from", value.get("source"))
    metrics = value.get("metrics", {})
    for metric in ("full_style", "perspective", "words"):
        row = metrics.get(metric)
        if row:
            print(f"  {metric} n={row['n']} {row['mean_diff']} [{row['ci_low']}, {row['ci_high']}]")
