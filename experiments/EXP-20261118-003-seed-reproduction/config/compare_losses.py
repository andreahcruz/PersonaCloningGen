import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
new = json.loads((EXP / "adapter/checkpoint-250/trainer_state.json").read_text(encoding="utf-8"))
old = json.loads((
    ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250/trainer_state.json"
).read_text(encoding="utf-8"))
new_rows = {row["step"]: row for row in new["log_history"] if "loss" in row}
old_rows = {row["step"]: row for row in old["log_history"] if "loss" in row}
steps = sorted(set(new_rows) & set(old_rows))
gaps = [new_rows[step]["loss"] - old_rows[step]["loss"] for step in steps]
bands = {}
for start, end in ((1, 50), (51, 100), (101, 150), (151, 200), (201, 250)):
    group = [new_rows[step]["loss"] - old_rows[step]["loss"] for step in steps if start <= step <= end]
    bands[f"{start}-{end}"] = {
        "mean_gap": sum(group) / len(group),
        "mean_new": sum(new_rows[step]["loss"] for step in steps if start <= step <= end) / len(group),
        "mean_old": sum(old_rows[step]["loss"] for step in steps if start <= step <= end) / len(group),
    }
seen = 0
for path in sorted((EXP / "metrics").glob("training*.json")):
    report = json.loads(path.read_text(encoding="utf-8"))
    seen += int(report.get("supervised_tokens_seen") or 0)
prior = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/raw/validation_generations.jsonl"
sample = json.loads(prior.read_text(encoding="utf-8").splitlines()[0])
print(json.dumps({
    "paired_steps": len(steps),
    "mean_gap_new_minus_old": sum(gaps) / len(gaps),
    "mean_abs_gap": sum(abs(gap) for gap in gaps) / len(gaps),
    "max_abs_gap": max(abs(gap) for gap in gaps),
    "bands": bands,
    "supervised_tokens_seen_sum": seen,
    "prior_generation_keys": sorted(sample),
}, indent=2))
