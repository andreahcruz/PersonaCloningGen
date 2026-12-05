import json
from pathlib import Path

EXP = Path("experiments/EXP-20261127-005-dpo-scale-128/metrics")
steps = [json.loads(line) for line in (EXP / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
panel = [json.loads(line) for line in (EXP / "panel.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
refs = json.loads((EXP / "references.json").read_text(encoding="utf-8"))
print("n_steps", len(steps), "last", steps[-1]["step"], "ref_seconds", refs.get("__seconds__"))
print("step1", round(steps[0]["loss"], 4), "margin", round(steps[0]["preference_margin"], 3))
for label, rows in (("pass1", steps[:128]), ("pass2", steps[128:])):
    losses = [row["loss"] for row in rows]
    print(label, "mean_loss", round(sum(losses) / len(losses), 4), "zero", sum(item < 1e-3 for item in losses), "acc", sum(row["preference_accuracy"] for row in rows))
print("first_loss_below_1e-3", next(row["step"] for row in steps if row["loss"] < 1e-3))
print("l1", round(steps[-1]["adapter_l1_from_init"], 2), "peak", max(row["peak_allocated_mib"] for row in steps), "nvidia", max(row["nvidia_used_mib"] for row in steps), "shared", max(row["shared_mib"] for row in steps))
print("mean_step_s", round(sum(row["step_seconds"] for row in steps) / len(steps), 3), "tokens", sum(row["supervised_tokens"] for row in steps))
for step in (0, 32, 128, 256):
    rows = [item for item in panel if item["step"] == step]
    chosen = sum(item["chosen_delta"] for item in rows) / len(rows)
    rejected = sum(item["rejected_delta"] for item in rows) / len(rows)
    cpt = sum(item["chosen_per_token"] for item in rows) / len(rows)
    rpt = sum(item["rejected_per_token"] for item in rows) / len(rows)
    print("panel", step, "chosen", round(chosen, 2), "rejected", round(rejected, 2), "per", round(cpt, 4), round(rpt, 4), "margin", round(0.1 * (chosen - rejected), 2))
