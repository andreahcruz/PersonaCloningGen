import json
from pathlib import Path
EXP = Path("experiments/EXP-20261127-007-dpo-full-blog/metrics")
steps = [json.loads(line) for line in (EXP / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
exposure = json.loads((EXP / "token_exposure.json").read_text(encoding="utf-8"))
print("steps", len(steps), "first_below", next((row["step"] for row in steps if row["pre_update_loss"] < 0.001), None))
print("trunc_c", exposure["chosen_truncated"], "trunc_r", exposure["rejected_truncated"], "eot_c", exposure["chosen_eot"], "eot_r", exposure["rejected_eot"])
print("tokens", sum(row["supervised_tokens"] for row in steps), "mean_s", round(sum(row["step_seconds"] for row in steps) / len(steps), 2))
print("nvidia", max(row["nvidia_used_mib"] for row in steps), "shared", max(row["shared_mib"] for row in steps), "l1", round(steps[-1]["adapter_l1_from_init"], 1))
for step in (32, 394, 789, 1577, 3154):
    row = next(item for item in steps if item["step"] == step)
    print("step", step, "loss", round(row["pre_update_loss"], 4), "margin", round(row["pre_update_margin"], 2), "grad", round(row["grad_norm"], 4), "update", round(row["update_norm"], 5), "l1", round(row["adapter_l1_from_init"], 1))
panel = [json.loads(line) for line in (EXP / "panel.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for step in (0, 1577, 3154):
    rows = [item for item in panel if item["step"] == step]
    if not rows:
        continue
    print("panel", step, "n", len(rows), "chosen", round(sum(item["chosen_delta"] for item in rows) / len(rows), 2), "rejected", round(sum(item["rejected_delta"] for item in rows) / len(rows), 2))
