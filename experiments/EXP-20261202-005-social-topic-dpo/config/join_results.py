"""Join topic codes with mechanical scores. Does not change either file."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
EXP = Path(__file__).resolve().parents[1]
mechanical = list(csv.DictReader((EXP / "metrics/mechanical_scores.csv").open(encoding="utf-8")))
base_b = json.loads((EXP / "metrics/semantic_panel_b_step735.json").read_text(encoding="utf-8"))["codes"]
step = json.loads((EXP / "metrics/semantic_step86.json").read_text(encoding="utf-8"))["codes"]
panel_a_base = {
    "c-churn-x": "direct", "c-efficiency-x": "partial", "c-enterprise-x": "neighboring",
    "c-hiring-x": "neighboring", "c-leadership-x": "partial", "c-metrics-x": "direct",
    "c-pmf-x": "neighboring", "c-pricing-x": "direct", "c-scaling-x": "partial", "c-success-x": "direct",
    "c-churn-linkedin": "direct", "c-efficiency-linkedin": "ambiguous", "c-enterprise-linkedin": "direct",
    "c-hiring-linkedin": "direct", "c-leadership-linkedin": "direct", "c-metrics-linkedin": "neighboring",
    "c-pmf-linkedin": "direct", "c-pricing-linkedin": "direct", "c-scaling-linkedin": "direct",
    "c-success-linkedin": "direct",
}
lookup = {}
for key, code in panel_a_base.items():
    lookup[("dpo735", key)] = code
for key, item in base_b.items():
    lookup[("step735", key)] = item["code"]
for key, item in step.items():
    lookup[("step_0086", key)] = item["code"]
rows = []
for row in mechanical:
    if row["stage"] == "screen":
        continue
    name = "dpo735" if row["stage"] == "confirmation" else row["name"]
    code = lookup.get((name, row["key"]))
    if code is None and row["name"] == "step735":
        code = lookup.get(("step735", row["key"]))
    if row["stage"] == "confirmation":
        code = lookup.get(("dpo735", row["key"]))
    if row["name"] == "step_0086":
        code = lookup.get(("step_0086", row["key"]))
    finished = row["finished"] == "True"
    platform = row["platform_ok"] == "True"
    rows.append({
        "name": row["name"], "stage": row["stage"], "key": row["key"], "medium": row["medium"],
        "code": code, "finished": finished, "platform": platform,
        "joint": finished and platform and code == "direct",
        "style": row["style"], "repetition": row["repetition"],
    })
summary = {}
for row in rows:
    bucket = summary.setdefault(f"{row['name']}|{row['stage']}|{row['medium']}", [])
    bucket.append(row)
out = {}
for key, items in sorted(summary.items()):
    codes = Counter(item["code"] for item in items)
    out[key] = {
        "n": len(items),
        "codes": dict(codes),
        "finished": sum(item["finished"] for item in items),
        "platform": sum(item["platform"] for item in items),
        "joint": sum(item["joint"] for item in items),
    }
(EXP / "metrics/joint_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
missing = [row for row in rows if row["code"] is None]
print("missing", len(missing))
