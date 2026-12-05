import json
from pathlib import Path
p = json.loads(Path("experiments/EXP-20261127-006-dpo-lr-5e-7/metrics/paired.json").read_text(encoding="utf-8"))
keys = ["full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "repetition", "citation_artifact", "source_8grams", "new_digit_count", "sentence_final", "hit_max_new_tokens"]
for arm in ("low_lr_step128", "low_lr_step256", "scale128_step256", "checkpoint_250", "original_dpo"):
    b = p["means"][arm]
    print(arm, "style", round(b["full_style"], 3), "persp", round(b["perspective"], 3), "words", round(b["words"], 1), "cite", round(b["citation_artifact"], 3), "sf", b["sentence_final_n"], "cap", b["cap_n"], "eot", b["end_of_turn_n"])
for name, block in p["paired"].items():
    print("==", name)
    for key in keys:
        d = block[key]
        print(f"  {key}: {d['mean_diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] n={d['n']}")
