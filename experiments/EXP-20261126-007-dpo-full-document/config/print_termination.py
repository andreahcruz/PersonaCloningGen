import json
from collections import defaultdict
from pathlib import Path

rows = [
    json.loads(line)
    for line in Path("experiments/EXP-20261126-007-dpo-full-document/metrics/termination.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
by = defaultdict(list)
for row in rows:
    by[row["arm"]].append(row)

def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None

for arm, group in by.items():
    articles = [row for row in group if row.get("kind") != "incomplete_draft_prefix"]
    drafts = [row for row in group if row.get("kind") == "incomplete_draft_prefix"]
    final = [row for row in articles if row["sentence_final"]]
    other = [row for row in articles if not row["sentence_final"]]
    print(arm)
    print("  articles", len(articles), "final", len(final), "nonfinal", len(other), "drafts", len(drafts))
    print("  end_eos final", round(mean([row["end_eos"] for row in final]), 3),
          "nonfinal", round(mean([row["end_eos"] for row in other]), 3),
          "all", round(mean([row["end_eos"] for row in articles]), 3))
    print("  interior_eos", round(mean([row.get("interior_eos") for row in articles]), 3),
          "interior_true", round(mean([row.get("interior_true") for row in articles]), 3))
    print("  draft_end_eos", round(mean([row["end_eos"] for row in drafts]), 3), "ids", [row["id"] for row in drafts])
    for row in other:
        print("   nonfinal", row["id"], "end", round(row["end_eos"], 3), "interior_eos", round(row.get("interior_eos", 0), 3))
