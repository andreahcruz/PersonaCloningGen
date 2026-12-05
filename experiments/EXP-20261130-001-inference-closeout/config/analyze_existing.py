"""Describe stored multitask pass-2 drafts. Does not generate."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "ending", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ending)

indep = ROOT / "experiments/EXP-20261129-002-independent-adapter-selection"
rows = []
for line in (indep / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("arm") == "multitask_pass2":
        rows.append(row)
scored = {}
for line in (indep / "metrics/scored.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row.get("arm") == "multitask_pass2":
        scored[(row["panel_index"], row["seed"])] = row
tokens = sorted(int(row["generated_tokens"]) for row in rows)
words = sorted(len((row.get("answer") or "").split()) for row in rows)

def pct(values, q):
    index = min(len(values) - 1, max(0, int(round((q / 100) * (len(values) - 1)))))
    return values[index]

stops = Counter(row["stop_reason"] for row in rows)
by_stop = Counter()
classes = Counter()
for row in rows:
    label = ending.classify(row.get("answer") or "")
    classes[label] += 1
    if label in ending.HIGH_CONFIDENCE:
        by_stop[row["stop_reason"]] += 1
style_by_len = []
for row in rows:
    item = scored[(row["panel_index"], row["seed"])]
    style_by_len.append((int(row["generated_tokens"]), item["full_style"], item["fixed_200_style"], item["fixed_400_style"], item["words"]))
short = [item for item in style_by_len if item[0] < 800]
long = [item for item in style_by_len if item[0] >= 2008]
print(json.dumps({
    "n": len(rows),
    "tokens": {"min": tokens[0], "p50": pct(tokens, 50), "p90": pct(tokens, 90), "max": tokens[-1]},
    "words": {"min": words[0], "p50": pct(words, 50), "p90": pct(words, 90), "max": words[-1]},
    "stops": dict(stops),
    "ending_class": dict(classes),
    "incomplete_by_stop": dict(by_stop),
    "style_under_800": None if not short else round(sum(item[1] for item in short) / len(short), 4),
    "style_at_cap": None if not long else round(sum(item[1] for item in long) / len(long), 4),
    "n_under_800": len(short),
    "n_at_cap": len(long),
    "fixed200_under_800": None if not short else round(sum(item[2] for item in short if item[2] is not None) / max(1, sum(item[2] is not None for item in short)), 4),
    "fixed200_at_cap": None if not long else round(sum(item[2] for item in long if item[2] is not None) / max(1, sum(item[2] is not None for item in long)), 4),
}, indent=2))
