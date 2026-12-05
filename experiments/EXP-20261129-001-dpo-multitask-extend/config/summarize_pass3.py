"""Summarize pass-3 training steps. Does not train."""
import json
from collections import defaultdict
from pathlib import Path
steps = [json.loads(line) for line in Path("experiments/EXP-20261129-001-dpo-multitask-extend/metrics/steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
print("n", len(steps), "first", steps[0]["step"], "last", steps[-1]["step"])
print("mean_s", round(sum(row["step_seconds"] for row in steps) / len(steps), 3))
print("nvidia", max(row["nvidia_used_mib"] for row in steps), "shared", max(row["shared_mib"] for row in steps))
print("l1", round(steps[-1]["adapter_l1_from_resume"], 2), "loss", steps[-1]["pre_update_loss"], "update", steps[-1]["update_norm"])
by = defaultdict(list)
for row in steps:
    by[row["task_key"]].append(row)
for task, rows in sorted(by.items()):
    print(task, "n", len(rows), "loss", round(sum(row["pre_update_loss"] for row in rows) / len(rows), 6),
          "grad", round(sum(row["grad_norm"] for row in rows) / len(rows), 6),
          "update", round(sum(row["update_norm"] for row in rows) / len(rows), 6),
          "chosen", round(sum(row["chosen_delta"] for row in rows) / len(rows), 2),
          "rejected", round(sum(row["rejected_delta"] for row in rows) / len(rows), 2),
          "below", sum(row["pre_update_loss"] < 0.001 for row in rows))
