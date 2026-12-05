import json
from collections import defaultdict
from pathlib import Path
rows = [json.loads(line) for line in (Path(__file__).resolve().parents[1] / "metrics/scored.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

def mean(values):
    values = [float(value) for value in values if value is not None]
    return None if not values else round(sum(values) / len(values), 4)

groups = defaultdict(list)
for row in rows:
    groups[(row["phase"], row.get("config"))].append(row)
for key, group in sorted(groups.items()):
    print(key, "n", len(group),
          "style", mean([row["full_style"] for row in group]),
          "p200", mean([row["fixed_200_style"] for row in group]),
          "p400", mean([row["fixed_400_style"] for row in group]),
          "persp", mean([row["perspective"] for row in group]),
          "topic", mean([row["topic_coverage"] for row in group]),
          "rep", mean([row["repetition"] for row in group]),
          "words", mean([row["words"] for row in group]),
          "tokens", mean([row["generated_tokens"] for row in group]),
          "sec", mean([row["seconds"] for row in group]),
          "eos", sum(row["stop_reason"] == "eos" for row in group),
          "cap", sum(row["stop_reason"] == "length" for row in group),
          "incomplete", sum(row["high_confidence_incomplete"] for row in group),
          "cite", sum(row["citation_artifact"] for row in group),
          "hist_prefix", sum(row["historical_2008_is_prefix"] for row in group),
          "hist_equal", sum(row["matches_historical_text"] for row in group))
print("--- panel rows")
for row in rows:
    if row["phase"] == "panel":
        print(row["prompt_id"], row["stop_reason"], row["generated_tokens"], row["words"],
              round(row["full_style"], 3), round(row["perspective"], 3),
              row["ending_class"], row["high_confidence_incomplete"],
              row["matches_historical_text"], row["historical_2008_is_prefix"],
              round(row["repetition"] or 0, 3), row["citation_artifact"])
