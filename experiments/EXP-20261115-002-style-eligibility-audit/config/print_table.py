import json
from pathlib import Path

rows = json.loads(
    Path("experiments/EXP-20261115-002-style-eligibility-audit/raw/auxiliary_only_blogs.json").read_text(
        encoding="utf-8"
    )
)
labels = json.loads(
    Path("experiments/EXP-20261115-002-style-eligibility-audit/raw/label_records.json").read_text(
        encoding="utf-8"
    )
)
lines = []
for row in rows:
    opening = row["tasks"].get("opening")
    cont = row["tasks"].get("continuation")
    ow = opening["words"] if opening else 0
    cw = cont["words"] if cont else 0
    prefix = row["words"] - ow - cw - row["uncovered_tail_words"]
    lines.append(
        "\t".join(
            [
                row["source_id"],
                row["group_id"],
                str(row["words"]),
                str(row["body_tokens"]),
                "+".join(sorted(row["tasks"])),
                str(ow),
                str(opening["body_tokens"] if opening else 0),
                str(cw),
                str(cont["body_tokens"] if cont else 0),
                str(prefix),
                str(row["uncovered_tail_words"]),
                row["title"].replace("\t", " "),
            ]
        )
    )
Path("experiments/EXP-20261115-002-style-eligibility-audit/raw/blog_table.tsv").write_text(
    "\n".join(lines), encoding="utf-8"
)
for pilot in ("x-014", "linkedin-020", "linkedin-023"):
    row = next(item for item in labels if item["pilot_id"] == pilot and item["file"] == "rerun")
    print("=" * 20, pilot, row["source_id"], row["words"], row["body_tokens"])
    print("topic:", row["topic"])
    print("angle:", row["angle"])
    print("abstain", row["abstain"], "suppressed", row["angle_suppressed"])
    print(row["body"][:900])
    print()
