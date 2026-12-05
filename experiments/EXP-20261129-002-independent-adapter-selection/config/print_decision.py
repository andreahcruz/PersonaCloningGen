import json
from pathlib import Path
report = json.loads(Path("experiments/EXP-20261129-002-independent-adapter-selection/metrics/paired.json").read_text(encoding="utf-8"))
metrics = ("full_style", "perspective", "fixed_200_style", "fixed_400_style", "topic_coverage", "repetition", "words", "citation_artifact", "hit_max_new_tokens", "high_confidence_incomplete", "sentence_final", "new_digit_count")
for name, item in report["paired"].items():
    print(name)
    for metric in metrics:
        row = item[metric]
        print(f"  {metric} n={row['n']} {row['mean_diff']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]")
