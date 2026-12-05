"""Collect stored development means and paired contrasts. Does not rescore."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BLOG = json.loads((ROOT / "experiments/EXP-20261127-007-dpo-full-blog/metrics/paired.json").read_text(encoding="utf-8"))
MULTI = json.loads((ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/metrics/paired.json").read_text(encoding="utf-8"))
EXT = json.loads((ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/metrics/paired.json").read_text(encoding="utf-8"))
METRICS = (
    "full_style", "fixed_200_style", "fixed_400_style", "perspective", "topic_coverage",
    "words", "repetition", "citation_artifact", "source_8grams", "new_digit_count",
    "sentence_final", "hit_max_new_tokens",
)
rows = []
for source, name, arm in (
    (BLOG, "full_blog", "checkpoint_250"),
    (BLOG, "full_blog", "blog_pass1"),
    (BLOG, "full_blog", "blog_pass2"),
    (MULTI, "multitask", "multitask_pass1"),
    (MULTI, "multitask", "multitask_pass2"),
    (EXT, "multitask_continuation", "multitask_pass3"),
):
    for metric in METRICS:
        rows.append({
            "record": "mean", "source": name, "name": arm, "metric": metric,
            "n": "", "estimate": source["means"][arm][metric], "ci_low": "", "ci_high": "",
        })
contrasts = [
    (BLOG, "blog_pass1_minus_checkpoint_250"),
    (BLOG, "blog_pass2_minus_blog_pass1"),
    (BLOG, "blog_pass2_minus_checkpoint_250"),
    (MULTI, "multitask_pass1_minus_checkpoint_250"),
    (MULTI, "multitask_pass2_minus_checkpoint_250"),
    (MULTI, "multitask_pass2_minus_multitask_pass1"),
    (EXT, "multitask_pass3_minus_multitask_pass2"),
    (EXT, "multitask_pass3_minus_checkpoint_250"),
]
for source, key in contrasts:
    for metric in METRICS:
        item = source["paired"][key][metric]
        rows.append({
            "record": "paired_difference", "source": key, "name": key, "metric": metric,
            "n": item["n"], "estimate": item["mean_diff"], "ci_low": item["ci_low"], "ci_high": item["ci_high"],
        })
destination = ROOT / "research_campaign/FINAL_DEVELOPMENT_COMPARISON.csv"
with destination.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["record", "source", "name", "metric", "n", "estimate", "ci_low", "ci_high"])
    writer.writeheader()
    writer.writerows(rows)
print(len(rows))
