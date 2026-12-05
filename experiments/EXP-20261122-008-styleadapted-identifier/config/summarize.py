"""Print the development contrasts and the full-run loss. Does not rescore."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
contrasts = json.loads((EXP / "metrics" / "development_contrasts.json").read_text(encoding="utf-8"))
keep = {"full_style", "fixed_200_style", "perspective", "topic_coverage", "words", "source_8grams", "sentence_final_rate", "citation_rate", "repetition", "tokens"}
for row in contrasts["contrasts"]:
    if row["metric"] not in keep:
        continue
    print(
        f"{row['left']} -> {row['right']} {row['metric']}: n={row.get('n')} "
        f"mean={row.get('mean_diff')} ci=[{row.get('ci_low')}, {row.get('ci_high')}]"
    )

first = json.loads((EXP / "metrics" / "training_interrupted_step57.json").read_text(encoding="utf-8"))
second = json.loads((EXP / "metrics" / "training.json").read_text(encoding="utf-8"))
losses = {}
for blob in (first, second):
    for row in blob["logs"]:
        if row.get("loss") is not None:
            losses[row["step"]] = row["loss"]
print("loss_steps", len(losses), "mean", sum(losses.values()) / len(losses))
print("ram_min_first", min(row["available_ram_bytes"] for row in first["logs"]))
print("ram_min_second", min(row["available_ram_bytes"] for row in second["logs"]))
print("gpu_peak_first", max(row["gpu_peak_allocated"] for row in first["logs"]))
print("gpu_peak_second", max(row["gpu_peak_allocated"] for row in second["logs"]))
print("gpu_free_min_second", min(row["gpu_free_bytes"] for row in second["logs"]))
