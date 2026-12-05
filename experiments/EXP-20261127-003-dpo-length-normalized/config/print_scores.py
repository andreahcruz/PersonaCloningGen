import json
from pathlib import Path
data = json.loads(Path("experiments/EXP-20261127-003-dpo-length-normalized/metrics/paired.json").read_text(encoding="utf-8"))
keys = ["full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "repetition", "source_8grams", "new_digit_count", "sentence_final", "citation_artifact", "hit_max_new_tokens", "sentence_final_n", "cap_n", "end_of_turn_n"]
for arm, means in data["means"].items():
    print(arm)
    for key in keys:
        value = means.get(key)
        print(" ", key, None if value is None else round(value, 4))
for name in ("length_norm_step24_minus_full_document_step24", "length_norm_step12_minus_full_document_step12", "length_norm_step24_minus_original_dpo", "length_norm_step24_minus_checkpoint_250", "length_norm_step24_minus_unmodified_llama"):
    print(name)
    for key in ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "words", "sentence_final", "citation_artifact", "topic_coverage", "source_8grams", "repetition", "hit_max_new_tokens", "new_digit_count"):
        row = data["paired"][name][key]
        print(f"  {key} n={row['n']} mean={row['mean_diff']} ci=({row['ci_low']},{row['ci_high']})")
