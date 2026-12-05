import json
from pathlib import Path
p = json.loads(Path("experiments/EXP-20261127-005-dpo-scale-128/metrics/paired.json").read_text(encoding="utf-8"))
keys = ["full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "repetition", "citation_artifact", "source_8grams", "new_digit_count", "sentence_final", "hit_max_new_tokens"]
print("MEANS")
for arm, block in p["means"].items():
    print(arm, "style", round(block["full_style"], 3), "p200", round(block["fixed_200_style"], 3), "p400", round(block["fixed_400_style"], 3), "persp", round(block["perspective"], 3), "topic", round(block["topic_coverage"], 3), "words", round(block["words"], 1), "cite", round(block["citation_artifact"], 3), "src", round(block["source_8grams"], 3), "digits", round(block["new_digit_count"], 2), "sf", block["sentence_final_n"], "cap", block["cap_n"], "eot", block["end_of_turn_n"], "rep", round(block["repetition"], 5))
for name, block in p["paired"].items():
    print("==", name)
    for key in keys:
        d = block[key]
        print(f"  {key}: {d['mean_diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] n={d['n']}")
