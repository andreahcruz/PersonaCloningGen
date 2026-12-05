import json
from pathlib import Path

rows = json.loads(
    Path("experiments/EXP-20261115-002-style-eligibility-audit/raw/auxiliary_only_blogs.json").read_text(
        encoding="utf-8"
    )
)
print("n", len(rows))
for row in rows:
    tasks = "+".join(sorted(row["tasks"]))
    spans = []
    for name, task in row["tasks"].items():
        spans.append(
            f"{name}:{task['span'][0]}-{task['span'][1]} w{task['words']} tok{task['body_tokens']}"
        )
    title = row["title"].replace("\n", " ")[:110]
    print(
        f"{row['source_id']}\t{row['group_id'][:12]}\t{row['words']}w/{row['body_tokens']}tok\t"
        f"tail{row['uncovered_tail_words']}\t{row['admitted_authorship']}\t{tasks}\t{title}"
    )
    print("   ", " | ".join(spans), "designA", row["design_a_includes_complete"])
    if row["uncovered_tail_words"]:
        print("   TAIL:", row["uncovered_tail"].replace("\n", " ")[:180])
