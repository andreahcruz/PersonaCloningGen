import json
from pathlib import Path
EXP = Path("experiments/EXP-20261127-006-dpo-lr-5e-7/metrics")
steps = [json.loads(line) for line in (EXP / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
panel = [json.loads(line) for line in (EXP / "panel.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
print("n", len(steps), "elapsed_note last step", steps[-1]["step"])
print("first_below", next((row["step"] for row in steps if row["pre_update_loss"] < 0.001), None))
for row in steps:
    if row["step"] in (6, 12, 32, 64, 128, 192, 256):
        print("step", row["step"], "pre", round(row["pre_update_loss"], 4), "post", round(row["post_update_loss"], 4), "margin", round(row["pre_update_margin"], 3), "grad", round(row["grad_norm"], 4), "update", round(row["update_norm"], 5), "l1", round(row["adapter_l1_from_init"], 1), "adam", row.get("adam_exp_avg_l2"))
for name, rows in (("p1", steps[:128]), ("p2", steps[128:])):
    print(name, "mean_pre", round(sum(r["pre_update_loss"] for r in rows) / len(rows), 4), "mean_update", round(sum(r["update_norm"] for r in rows) / len(rows), 5), "mean_grad", round(sum(r["grad_norm"] for r in rows) / len(rows), 4))
print("peak", max(r["peak_allocated_mib"] for r in steps), "nvidia", max(r["nvidia_used_mib"] for r in steps), "shared", max(r["shared_mib"] for r in steps), "mean_s", round(sum(r["step_seconds"] for r in steps) / len(steps), 2))
for step in (6, 32, 128, 256):
    rows = [r for r in panel if r["step"] == step]
    if not rows:
        continue
    chosen = sum(r["chosen_delta"] for r in rows) / len(rows)
    rejected = sum(r["rejected_delta"] for r in rows) / len(rows)
    visited = [r for r in rows if r["visited"]]
    unseen = [r for r in rows if not r["visited"]]
    def mean(items, key):
        return None if not items else round(sum(r[key] for r in items) / len(items), 2)
    print("panel", step, "all", round(chosen, 2), round(rejected, 2), "visited", len(visited), mean(visited, "rejected_delta"), "unseen", len(unseen), mean(unseen, "rejected_delta"))
