import json
from pathlib import Path

direct = [json.loads(line) for line in Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/direct_steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
panel = [json.loads(line) for line in Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/direct_panel.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
short = [json.loads(line) for line in Path("experiments/EXP-20261126-007-dpo-full-document/metrics/short_896_steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
refs = json.loads(Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/direct_references.json").read_text(encoding="utf-8"))
print("direct steps", len(direct), "loss24", direct[-1]["loss"], "l1", direct[-1]["adapter_l1_from_init"], "peak", max(row["peak_allocated_mib"] for row in direct), "nv", max(row["nvidia_used_mib"] for row in direct), "shared", max(row["shared_mib"] for row in direct))
print("short loss1", short[0]["loss"], "loss24", short[-1]["loss"], "l1", short[-1]["adapter_l1_from_init"])
print("init refs chosen mean", sum(row["chosen_logprob"] for row in refs.values()) / 12)
print("init refs rejected mean", sum(row["rejected_logprob"] for row in refs.values()) / 12)
for step in (0, 12, 24):
    rows = [row for row in panel if row["step"] == step]
    chosen = sum(row["chosen_delta"] for row in rows) / len(rows)
    rejected = sum(row["rejected_delta"] for row in rows) / len(rows)
    total = abs(chosen) + abs(rejected)
    print(step, "chosen", round(chosen, 2), "rejected", round(rejected, 2), "rejected_share", round(abs(rejected) / total, 3) if total else None, "per_tok_c", round(sum(row["chosen_per_token"] for row in rows) / len(rows), 3), "per_tok_r", round(sum(row["rejected_per_token"] for row in rows) / len(rows), 3))
print("negative raw margins", sum(row["raw_margin"] <= 0 for row in direct), "mean loss", sum(row["loss"] for row in direct) / len(direct))
print("step24 raw", direct[-1]["raw_margin"], "chosen_delta", direct[-1]["chosen_delta"], "rejected_delta", direct[-1]["rejected_delta"])
