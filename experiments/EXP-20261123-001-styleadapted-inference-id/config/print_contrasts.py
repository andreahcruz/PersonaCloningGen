import json
from pathlib import Path

payload = json.loads(Path("experiments/EXP-20261123-001-styleadapted-inference-id/metrics/contrasts.json").read_text(encoding="utf-8"))
keep = {"full_style", "fixed_200_style", "perspective", "topic_coverage", "words", "sentence_final_rate"}
for row in payload["contrasts"]:
    if row["metric"] not in keep:
        continue
    print(
        f"{row['left']} -> {row['right']} {row['metric']}: n={row.get('n')} "
        f"mean={row.get('mean_diff')} ci=[{row.get('ci_low')}, {row.get('ci_high')}]"
    )
