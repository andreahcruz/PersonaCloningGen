"""Extra confirmation counts used by the written reports."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "metrics" / "confirm_scored.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
summary = json.loads((EXP / "metrics" / "confirm_summary.json").read_text(encoding="utf-8"))

print("scored", len(rows))
print("--- primary strata ---")
for row in summary["contrasts"]:
    if row["left"] == "arm_a|p2" and row["right"] == "arm_b|p2":
        print(
            f"{row['metric']:28} {row['stratum']:14} n={row['n']:3} "
            f"mean={row['mean_diff']:+.3f} ci=[{row['ci_low']:+.3f},{row['ci_high']:+.3f}]"
        )

groups = defaultdict(list)
for row in rows:
    groups[(row["arm"], row["condition"])].append(row)

print("--- cell extras ---")
for key in sorted(groups):
    items = groups[key]
    copies = [r["copied_evidence_12grams"] for r in items]
    hyps = [r["hypothetical_money"] for r in items]
    money = [r["unsupported_money"] for r in items]
    words = [r["words"] for r in items]
    any_copy = sum(c > 0 for c in copies)
    print(
        key,
        "n", len(items),
        "med_words", statistics.median(words),
        "hyp_mean", round(statistics.fmean(hyps), 3),
        "hyp_drafts", sum(h > 0 for h in hyps),
        "money_mean", round(statistics.fmean(money), 3),
        "copy_mean", round(statistics.fmean(copies), 3),
        "copy_median", statistics.median(copies),
        "copy_drafts", any_copy,
        "copy_max", max(copies),
    )

gens = [json.loads(line) for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip() and "answer" in line]
print("generations", len(gens))
from collections import Counter
print(Counter((g["stage"], g["arm"]) for g in gens))
