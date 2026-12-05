import json
from pathlib import Path

rows = json.loads(Path("experiments/EXP-20261201-003-mixed-sft/metrics/scored.json").read_text(encoding="utf-8"))
by = {(row["adapter"], row["key"]): row for row in rows}
keys = ["blog-11", "blog-14", "blog-16", "x-founder", "x-pricing", "x-vp", "x-ai", "li-vp", "li-nrr", "fact-pellucid-22", "fact-pellucid-31", "fact-redcedar", "fact-redcedar-alt"]
for key in keys:
    base = by.get(("pass2", key))
    if not base:
        continue
    for name in ("preservation-40", "authentic-200", "synthetic-40"):
        row = by.get((name, key))
        if not row:
            continue
        print(
            f"{name:16} {key:18} style {row['style']:.3f} vs {base['style']:.3f} "
            f"delta {row['style'] - base['style']:+.3f} chars {row['chars']} vs {base['chars']} "
            f"topic {row['topic_coverage']} vs {base['topic_coverage']} req {row['required_hits']}/{row['required_total']} ceiling {row['hit_ceiling']}"
        )
