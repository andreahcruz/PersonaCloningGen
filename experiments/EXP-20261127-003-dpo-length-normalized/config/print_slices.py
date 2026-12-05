import json
from pathlib import Path
sens = json.loads(Path("experiments/EXP-20261127-003-dpo-length-normalized/metrics/length_sensitivity.json").read_text(encoding="utf-8"))
paired = json.loads(Path("experiments/EXP-20261127-003-dpo-length-normalized/metrics/paired.json").read_text(encoding="utf-8"))
row = paired["paired"]["full_document_step24_minus_checkpoint_250"]
for key in ("full_style", "perspective", "words"):
    item = row[key]
    print("full_minus_cp250", key, item["mean_diff"], item["ci_low"], item["ci_high"])
for name, block in sens["groups"].items():
    print(name, "n", block["n"])
    for key in ("full_style", "fixed_200_style", "perspective", "words"):
        item = block["metrics"][key]
        print(" ", key, "n", item["n"], "mean", item["mean_diff"], "ci", item["ci_low"], item["ci_high"])
steps = [json.loads(line) for line in Path("experiments/EXP-20261127-003-dpo-length-normalized/metrics/steps.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
print("peak", max(row["peak_allocated_mib"] for row in steps), "nvidia", max(row["nvidia_used_mib"] for row in steps), "shared", max(row["shared_mib"] for row in steps), "finite", all(row["grad_finite"] for row in steps))
