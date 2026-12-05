import json
from collections import Counter
from pathlib import Path

paired = json.loads(Path("experiments/EXP-20261126-007-dpo-full-document/metrics/paired.json").read_text(encoding="utf-8"))
metrics = [
    "full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage",
    "words", "sentence_final", "repetition", "citation_artifact", "source_8grams", "new_digit_count",
    "hit_max_new_tokens",
]
print("MEANS")
for arm, row in paired["means"].items():
    bits = [f"{metric}={row.get(metric)}" for metric in metrics]
    print(arm, "final_n", row.get("sentence_final_n"), "cap_n", row.get("cap_n"))
    print(" ", " ".join(bits))

print("\nPAIRED intervals that exclude 0, or all for the two main contrasts")
focus = {
    "optimized_896_step24_minus_replay_step24",
    "full_document_step24_minus_optimized_896_step24",
    "full_document_step24_minus_checkpoint_250",
    "full_document_step12_minus_optimized_896_step12",
    "optimized_896_step12_minus_replay_step12",
}
for name, block in paired["paired"].items():
    for metric, stats in block.items():
        low, high, mean = stats.get("ci_low"), stats.get("ci_high"), stats.get("mean_diff")
        excludes = low is not None and high is not None and (low > 0 or high < 0)
        if name in focus or excludes:
            if name in focus or excludes:
                flag = " EXCL" if excludes else ""
                if name in focus or excludes:
                    print(f"{name} {metric} {mean} [{low}, {high}] p={stats.get('p_value')} n={stats.get('n')}{flag}")
