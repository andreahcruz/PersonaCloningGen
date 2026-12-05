import json
from pathlib import Path
data = json.loads(Path("experiments/EXP-20261127-003-dpo-length-normalized/metrics/margin_comparison.json").read_text(encoding="utf-8"))
for step in ("12", "24"):
    print("STEP", step)
    for source, block in data["panels"][step].items():
        print(source)
        for key in (
            "mean_chosen_delta", "mean_rejected_delta", "mean_chosen_per_token_delta",
            "mean_rejected_per_token_delta", "mean_standard_margin", "mean_normalized_margin",
            "positive_standard", "positive_normalized",
            "standard_margin_vs_chosen_length_corr", "normalized_margin_vs_chosen_length_corr",
        ):
            value = block[key]
            print(" ", key, None if value is None else round(value, 4))
        row = block["blog236"]
        print("  blog236", {key: round(row[key], 4) if isinstance(row[key], float) else row[key] for key in row if key != "source"})
print("training", data["training"])
