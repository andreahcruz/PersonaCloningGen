"""Apply the frozen ending classifier to pass-3 drafts. Does not change the rules."""
import json
from collections import Counter
from pathlib import Path
import importlib.util

spec = importlib.util.spec_from_file_location(
    "ending", Path("experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
counts = Counter()
stops = Counter()
for line in Path("experiments/EXP-20261129-001-dpo-multitask-extend/raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("arm") != "multitask_pass3":
        continue
    counts[mod.classify(row.get("answer") or "")] += 1
    stops[row.get("stop_reason")] += 1
print("classes", dict(counts))
print("high", sum(counts[name] for name in mod.HIGH_CONFIDENCE))
print("stops", dict(stops))
