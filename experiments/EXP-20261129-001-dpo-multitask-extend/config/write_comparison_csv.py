"""Write the continuation comparison table from the stored paired report."""
import csv
import json
from pathlib import Path

report = json.loads(Path("experiments/EXP-20261129-001-dpo-multitask-extend/metrics/paired.json").read_text(encoding="utf-8"))
rows = []
for name, metrics in report["paired"].items():
    for metric, item in metrics.items():
        low, high = item["ci_low"], item["ci_high"]
        excludes = (low > 0 and high > 0) or (low < 0 and high < 0)
        rows.append({
            "comparison": name,
            "metric": metric,
            "n": item["n"],
            "mean_diff": item["mean_diff"],
            "ci_low": low,
            "ci_high": high,
            "interval_excludes_zero": "yes" if excludes else "no",
        })
destination = Path("research_campaign/MULTITASK_DPO_PASS_COMPARISON.csv")
with destination.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(len(rows))
