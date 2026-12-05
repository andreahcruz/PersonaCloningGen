import json
from pathlib import Path
paired = json.loads(Path("experiments/EXP-20261127-001-dpo-direct-and-completion/metrics/paired.json").read_text(encoding="utf-8"))
metrics = ["full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "sentence_final", "repetition", "citation_artifact", "source_8grams", "new_digit_count", "hit_max_new_tokens"]
for arm, row in paired["means"].items():
    print(arm, "final", row["sentence_final_n"], "cap", row["cap_n"], " ".join(f"{m}={None if row.get(m) is None else round(row[m], 3)}" for m in metrics))
print("---")
for name, block in paired["paired"].items():
    print(name)
    for metric in ("full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage", "words", "sentence_final", "citation_artifact", "source_8grams", "repetition"):
        stats = block[metric]
        excl = ""
        if stats["ci_low"] is not None and (stats["ci_low"] > 0 or stats["ci_high"] < 0):
            excl = " EXCL"
        print(f"  {metric} {stats['mean_diff']} [{stats['ci_low']}, {stats['ci_high']}] n={stats['n']}{excl}")
