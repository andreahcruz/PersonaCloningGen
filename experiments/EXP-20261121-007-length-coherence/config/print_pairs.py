import json
from collections import Counter
from pathlib import Path

d = json.loads(Path(r"experiments/EXP-20261121-007-length-coherence/metrics/panel_distances.json").read_text(encoding="utf-8"))
print("refs", d["reference_counts"])
for item in d["paired_checkpoint_minus_base"]:
    if item["span"] in {"full", "first_200_words", "first_400_words", "first_500_tokens"} and item["metric"] in {
        "full_style", "perspective", "local_coherence", "topic_coverage", "repetition", "fixed_400_style", "fixed_200_style"
    }:
        print(
            f"{item['span']:18} {item['metric']:18} n={item['n']:2} mean={item['mean_diff']:.3f} "
            f"ci=({item['ci_low']:.3f}, {item['ci_high']:.3f})"
        )
rows = d["rows"]
print(Counter((r["arm"], r["stop_reason"]) for r in rows))
print("sentence_final", Counter((r["arm"], r["sentence_final_full"]) for r in rows))
