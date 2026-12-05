import json
from pathlib import Path

p = json.loads(Path("experiments/EXP-20261127-004-dpo-sft-combined/metrics/paired.json").read_text(encoding="utf-8"))
keys = [
    "full_style", "fixed_200_style", "fixed_400_style", "perspective",
    "topic_coverage", "words", "repetition", "citation_artifact",
    "source_8grams", "new_digit_count", "sentence_final", "hit_max_new_tokens",
]
for name, block in p["paired"].items():
    print("==", name)
    for k in keys:
        d = block[k]
        print(f"  {k}: {d['mean_diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] n={d['n']}")
