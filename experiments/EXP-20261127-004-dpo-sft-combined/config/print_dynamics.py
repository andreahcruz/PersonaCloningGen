import json
from pathlib import Path
EXP = Path("experiments/EXP-20261127-004-dpo-sft-combined/metrics")
steps = [json.loads(line) for line in (EXP / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
panel = [json.loads(line) for line in (EXP / "panel.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
refs = json.loads((EXP / "references.json").read_text(encoding="utf-8"))["pairs"]
print("final l1", round(steps[-1]["adapter_l1_from_init"], 2))
print("peak", max(row["peak_allocated_mib"] for row in steps), "nvidia", max(row["nvidia_used_mib"] for row in steps), "shared", max(row["shared_mib"] for row in steps))
print("finite", all(row["grad_finite"] for row in steps))
for step in (6, 12, 18, 24):
    row = next(item for item in steps if item["step"] == step)
    print("checkpoint", step, "dpo", round(row["dpo_loss"], 4), "sft", round(row["sft_loss"], 4), "dpo_g", round(row.get("dpo_grad_norm", 0), 3), "sft_g", round(row.get("weighted_sft_grad_norm", 0), 3), "cos", None if row.get("gradient_cosine") is None else round(row["gradient_cosine"], 3))
for step in (0, 12, 24):
    rows = [item for item in panel if item["step"] == step]
    chosen = sum(item["chosen_delta"] for item in rows) / len(rows)
    rejected = sum(item["rejected_delta"] for item in rows) / len(rows)
    print("panel", step, "chosen", round(chosen, 2), "rejected", round(rejected, 2), "margin", round(0.1 * (chosen - rejected), 2))
    long = next(item for item in rows if item["id"] == "blog:236")
    print("  blog236", round(long["chosen_delta"], 2), round(long["rejected_delta"], 2), "per", round(long["chosen_per_token"], 4), round(long["rejected_per_token"], 4))
print("sft loss step1", round(steps[0]["sft_loss"], 4), "step24", round(steps[-1]["sft_loss"], 4))
print("mean sft", round(sum(row["sft_loss"] for row in steps) / len(steps), 4))
