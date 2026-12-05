import json
from pathlib import Path

d = json.loads(Path("experiments/EXP-20261116-001-raw-text-style-transfer/metrics/comparison.json").read_text(encoding="utf-8"))
metrics = ["style_distance", "perspective_distance", "task_adherence", "writing_quality", "completion", "format_pass", "copy_pass", "word_count"]
for label in ("style_minus_checkpoint_250", "style_minus_baseline", "baseline_minus_checkpoint_250"):
    print("\n==", label)
    block = d["comparisons"][label]
    for metric in metrics:
        for medium in ("pooled", "blog", "linkedin", "x", "talk"):
            item = block[metric][medium]
            if not item or item.get("n") in (0, None):
                continue
            print(f"{metric:22} {medium:10} n={item.get('n')} mean={item.get('mean_diff')} ci=[{item.get('ci_low')}, {item.get('ci_high')}]")
print("\nFIXED")
print(json.dumps(d["fixed_length_pairs"], indent=2))
print("copy", d["copy_failures"])
