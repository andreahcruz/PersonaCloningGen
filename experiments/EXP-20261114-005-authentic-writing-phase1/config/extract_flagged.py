"""Write the rerun packets for previously flagged ids, for the quality read."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
WATCH = [
    "x-006", "x-010", "x-014", "x-017", "x-018", "x-032", "x-045", "x-046", "x-050",
    "x-055", "x-075", "x-077", "x-080", "x-091",
    "linkedin-003", "linkedin-012", "linkedin-017", "linkedin-025", "linkedin-050",
    "linkedin-052", "linkedin-061", "linkedin-063", "linkedin-066", "linkedin-076",
    "linkedin-085", "linkedin-086", "linkedin-090",
]
wanted = set(WATCH)
rows = []
for line in (OUT / "raw" / "pilot_rerun_packets.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row["pilot_id"] in wanted:
        rows.append(row)
rows.sort(key=lambda row: WATCH.index(row["pilot_id"]))
parts = []
for row in rows:
    parts.append(
        f"## {row['pilot_id']} words={row['words']} abstain={row['abstain']} rule={row.get('abstain_rule')}\n"
        f"topic: {row.get('topic')}\nangle: {row.get('angle')}\n"
        f"BODY:\n{row['body']}\n"
    )
dest = OUT / "raw" / "rerun_flagged_review.txt"
dest.write_text("\n".join(parts), encoding="utf-8")
print(len(rows), dest.stat().st_size)
