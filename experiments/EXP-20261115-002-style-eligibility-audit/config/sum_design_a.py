import json
from pathlib import Path

root = Path("experiments/EXP-20261115-001-complete-document-sft")
train = json.loads((root / "metrics/training.json").read_text(encoding="utf-8"))
steps = train["steps"]
print("status", train.get("status"), "n_steps", len(steps))
print("keys", sorted(k for k in train if k != "steps"))
print("sum_supervised", sum(step["supervised_tokens"] for step in steps))
print("first", steps[0]["step"], "last", steps[-1]["step"])
print("finite_false", sum(not step["finite"] for step in steps))
formats = {}
for step in steps:
    for name, count in step["formats"].items():
        formats[name] = formats.get(name, 0) + count
print("format_visits", formats)
print("eval", train.get("evaluations") or train.get("eval"))
# other top-level scalars
for key, value in train.items():
    if key != "steps":
        text = json.dumps(value)
        print(key, text[:400])
