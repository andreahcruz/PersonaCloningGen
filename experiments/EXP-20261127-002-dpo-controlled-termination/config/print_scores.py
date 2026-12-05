import json
from pathlib import Path

data = json.loads(Path("experiments/EXP-20261127-002-dpo-controlled-termination/metrics/paired.json").read_text(encoding="utf-8"))
keys = [
    "full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage",
    "words", "repetition", "source_8grams", "new_digit_count", "sentence_final",
    "citation_artifact", "hit_max_new_tokens", "sentence_final_n", "cap_n", "end_of_turn_n",
]
for arm, means in data["means"].items():
    print(arm)
    for key in keys:
        value = means.get(key)
        print(" ", key, None if value is None else round(value, 4))
for name, block in data["paired"].items():
    print(name)
    for key in ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "words", "sentence_final", "citation_artifact", "repetition", "topic_coverage", "source_8grams", "hit_max_new_tokens"):
        row = block[key]
        print(f"  {key} n={row['n']} mean={row['mean_diff']} ci=({row['ci_low']},{row['ci_high']})")
