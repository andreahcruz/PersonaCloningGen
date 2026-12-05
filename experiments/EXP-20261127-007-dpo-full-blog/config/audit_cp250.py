"""Summarize the executed checkpoint-250 rows. Does not print response text."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"


def main() -> None:
    tasks = Counter()
    families = defaultdict(set)
    tokens = Counter()
    examples = Counter()
    ineligible = Counter()
    templates = {}
    with SFT.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row.get("source"), row.get("split"), row.get("admission"), row.get("task"))
            eligible = row.get("split") == "train" and row.get("admission") == "admitted"
            bucket = "eligible" if eligible else "ineligible"
            label = f"{bucket}|{row.get('task')}"
            examples[label] += 1
            if not eligible:
                ineligible[f"{row.get('source')}|{row.get('split')}|{row.get('admission')}"] += 1
                continue
            tasks[row.get("task")] += 1
            families[row.get("task")].add(row.get("group_id"))
            tokens[row.get("task")] += int(row.get("supervised_tokens") or 0)
            templates.setdefault(row.get("task"), (row.get("instruction") or "")[:140])
    record = {
        "eligible_examples": sum(tasks.values()),
        "eligible_by_task": dict(tasks),
        "eligible_families_by_task": {key: len(value) for key, value in families.items()},
        "supervised_tokens_by_task": dict(tokens),
        "ineligible_rows": dict(ineligible),
        "instruction_prefix": templates,
    }
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
