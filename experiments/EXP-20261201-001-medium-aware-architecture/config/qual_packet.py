"""Write a short excerpt packet from stored drafts. Does not generate."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw/runs.jsonl").open(encoding="utf-8") if line.strip()]
want = [
    "ablation|blog|development:00|A|A",
    "combo|blog|development:00|I|A",
    "ablation|blog|development:00|G|A",
    "ablation|blog|development:04|C|A",
    "ablation|blog|development:06|A|A",
    "ablation|x|development:00|A|A",
    "historical|x|development:00|historical|A",
    "combo|x|development:00|H|A",
    "combo|x|development:00|I|A",
    "ablation|x|development:06|A|A",
    "ablation|linkedin|development:04|A|A",
    "historical|linkedin|development:04|historical|A",
    "combo|linkedin|development:04|I|A",
    "ablation|linkedin|development:04|B|A",
    "ablation|linkedin|development:06|A|A",
    "combo|linkedin|development:00|I|A",
]
by = {row["key"]: row for row in rows}
parts = []
for key in want:
    row = by.get(key)
    if not row:
        parts.append(key + " MISSING")
        continue
    answer = row.get("answer") or ""
    parts.append("=" * 20)
    parts.append(
        f"{key} stop={row.get('stop_reason')} tok={row.get('generated_tokens')} "
        f"words={len(answer.split())} chars={len(answer)} prompt={row.get('prompt_tokens')} "
        f"drop={row.get('dropped_blocks')}"
    )
    parts.append(answer[:1100])
    parts.append("---TAIL---")
    parts.append(answer[-400:])
(EXP / "metrics/qual_packet.txt").write_text("\n".join(parts), encoding="utf-8")
print(len(parts))
