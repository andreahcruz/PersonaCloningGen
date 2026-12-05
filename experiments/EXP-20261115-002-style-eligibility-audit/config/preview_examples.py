import json
from pathlib import Path

rows = json.loads(
    Path("experiments/EXP-20261115-002-style-eligibility-audit/raw/auxiliary_only_blogs.json").read_text(
        encoding="utf-8"
    )
)
want = {"blog:262", "blog:269", "blog:756", "blog:944", "blog:2915", "blog:277", "blog:1236", "blog:1156"}
out = []
for row in rows:
    if row["source_id"] not in want:
        continue
    out.append("=" * 80)
    out.append(row["source_id"] + " | " + row["title"])
    out.append(f"words={row['words']} tokens={row['body_tokens']} tail_words={row['uncovered_tail_words']}")
    out.append("TAIL:\n" + row["uncovered_tail"][:800])
    for name, task in row["tasks"].items():
        text = task["passage"]
        out.append(f"\n--- {name} words={task['words']} tokens={task['body_tokens']} span={task['span']}")
        out.append(text[:900])
        if len(text) > 900:
            out.append("\n[...] \n")
            out.append(text[-400:])
Path("experiments/EXP-20261115-002-style-eligibility-audit/raw/example_preview.txt").write_text(
    "\n".join(out), encoding="utf-8"
)
print("wrote", len(out))
