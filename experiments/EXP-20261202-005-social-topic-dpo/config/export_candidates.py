"""Export short excerpts of eligible chosen candidates for review."""
import json
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_pairs import load_rows, frozen_groups, link_heavy
rows = [
    row for row in load_rows(frozen_groups())
    if row["platform"] and not row["promo"] and not row["title"] and not link_heavy(row["text"])
]
by = defaultdict(list)
for row in rows:
    by[(row["medium"], row["topic"])].append(row)
lines = ["# Eligible excerpts", ""]
for key in sorted(by):
    items = by[key]
    if len(items) <= 12:
        continue
    lines.append(f"## {key[0]} | {key[1]} | {len(items)}")
    for row in items[12:28]:
        excerpt = " ".join(row["text"].split())[:280]
        lines.append(f"- `{row['source_document_id']}` {excerpt}")
    lines.append("")
destination = Path(__file__).resolve().parents[1] / "metrics" / "candidate_excerpts.md"
destination.write_text("\n".join(lines), encoding="utf-8")
print(destination, "sections", len(by), "rows", len(rows))
