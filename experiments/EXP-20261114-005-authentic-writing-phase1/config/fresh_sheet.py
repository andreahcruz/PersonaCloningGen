import json
from collections import Counter
from pathlib import Path

root = Path(r"experiments/EXP-20261114-005-authentic-writing-phase1")
src = root / "SOCIAL_LABEL_VALIDATION.jsonl"
dst = root / "raw" / "fresh_review.txt"
clean = {
    "x": Path(r"data/cleaned/jasonlk_originals.jsonl"),
    "linkedin": Path(r"data/cleaned/jasonlemkinlinkedin.jsonl"),
}
bodies = {}
for medium, path in clean.items():
    for number, line in enumerate(path.open(encoding="utf-8"), 1):
        if line.strip():
            row = json.loads(line)
            bodies[(medium, number)] = row.get("text") or row.get("body") or row.get("content") or ""
rows = []
for line in src.open(encoding="utf-8"):
    if not line.strip():
        continue
    row = json.loads(line)
    row["body"] = bodies[(row["format"], int(row["source_line"]))]
    rows.append(row)
print("n", len(rows), "ids", len({row["source_document_id"] for row in rows}))
for medium in ("x", "linkedin"):
    group = [row for row in rows if row["format"] == medium]
    print(
        medium,
        "abstain", sum(row["abstain"] for row in group),
        "angle", sum(bool(row.get("angle")) for row in group),
        "short_angle", sum(row["words"] < 40 and bool(row.get("angle")) for row in group),
        "rules", dict(Counter((row.get("abstain_rule") or "model") for row in group if row["abstain"])),
        "splits", Counter(row["split"] for row in group),
    )
parts = []
for row in rows:
    body = " ".join(row["body"].split())
    parts.append(
        f"## {row['pilot_id']} w={row['words']} abs={int(row['abstain'])} rule={row.get('abstain_rule') or '-'}\n"
        f"topic: {row.get('topic')}\nangle: {row.get('angle')}\n"
        f"{body[:700]}\n"
    )
dst.write_text("\n".join(parts), encoding="utf-8")
print("chars", dst.stat().st_size)
