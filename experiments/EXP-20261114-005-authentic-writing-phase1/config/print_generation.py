import json
from pathlib import Path

p = json.loads(Path("experiments/EXP-20261114-005-authentic-writing-phase1/metrics/generation_summary.json").read_text(encoding="utf-8"))
print("groups", len(p))
for g in p:
    gt = g["generated_tokens_including_stop"]
    print(
        g["experiment"],
        g["model"],
        g["variant"],
        g["medium"],
        g["retrieval"],
        g["max_new_tokens"],
        g["n"],
        gt["mean"],
        gt["p50"],
        gt["min"],
        gt["max"],
        g["words"]["p50"],
        g["words"]["mean"],
        g["natural_eot_rate"],
        g["token_cap_rate"],
        g["stored_early_eos_rate"],
        g["mean_latency_seconds"],
        g["median_generated_over_authentic_p50"],
        g["share_of_authentic_body_tokens_within_budget"],
        g["stop_counts"],
    )
