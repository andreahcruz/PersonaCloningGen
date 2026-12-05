import json
from collections import Counter
from pathlib import Path

rows = [
    json.loads(line)
    for line in Path("experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
for arm in [
    "checkpoint_250", "original_dpo", "replay_step12", "replay_step24",
    "optimized_896_step12", "optimized_896_step24", "full_document_step12", "full_document_step24",
]:
    group = [row for row in rows if row["arm"] == arm]
    reasons = Counter(row.get("stop_reason") for row in group)
    filled = sum(1 for row in group if row.get("filled_missing_historical_rows"))
    inferred = sum(1 for row in group if row.get("stop_reason_inferred"))
    tokens = [row.get("generated_tokens") for row in group]
    caps = sum(1 for value in tokens if isinstance(value, int) and value >= 2008)
    print(arm, "n", len(group), "reasons", dict(reasons), "filled", filled, "inferred", inferred, "tokens_ge_2008", caps)

paired = json.loads(Path("experiments/EXP-20261126-007-dpo-full-document/metrics/paired.json").read_text(encoding="utf-8"))
for name in (
    "full_document_step24_minus_original_dpo",
    "full_document_step12_minus_checkpoint_250",
    "optimized_896_step24_minus_checkpoint_250",
):
    print("\n", name)
    for metric, stats in paired["paired"][name].items():
        print(f"  {metric} {stats['mean_diff']} [{stats['ci_low']}, {stats['ci_high']}] p={stats['p_value']} n={stats['n']}")
