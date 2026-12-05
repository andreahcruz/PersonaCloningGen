"""Apply the frozen ending classifier to the three multitask endpoints."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "ending", Path("experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py")
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
paths = {
    "multitask_pass1": Path("experiments/EXP-20261128-001-dpo-cp250-multitask/raw/generations.jsonl"),
    "multitask_pass2": Path("experiments/EXP-20261128-001-dpo-cp250-multitask/raw/generations.jsonl"),
    "multitask_pass3": Path("experiments/EXP-20261129-001-dpo-multitask-extend/raw/generations.jsonl"),
}
for arm, path in paths.items():
    counts = Counter()
    stops = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("arm") != arm or not str(row.get("prompt_id", "")).startswith("development:"):
            continue
        counts[mod.classify(row.get("answer") or "")] += 1
        stops[row.get("stop_reason")] += 1
    high = sum(counts[name] for name in mod.HIGH_CONFIDENCE)
    print(arm, "n", sum(counts.values()), "high", high, dict(counts), dict(stops))
