"""Print selected answers for the audit. Does not generate."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw/runs.jsonl").open(encoding="utf-8") if line.strip()]
want_prefix = ("context|", "topic|x|", "confirm|x|")
parts = []
for row in rows:
    key = row["key"]
    if not key.startswith(want_prefix):
        continue
    if key.startswith("context|") and row["condition"] not in {"none", "relevant_system", "distractor_system", "relevant_user"}:
        continue
    if key.startswith("context|x|") or key.startswith("context|blog|") or key.startswith("topic|x|") or key.startswith("confirm|x|") or key.startswith("context|linkedin|northwind-hire"):
        answer = row.get("answer") or ""
        parts.append("=" * 16)
        parts.append(f"{key} stop={row.get('stop_reason')} tok={row.get('generated_tokens')} chars={len(answer)} drop={row.get('dropped_blocks')}")
        parts.append(answer[:700])
        parts.append("---")
        parts.append(answer[-250:])
for row in rows:
    if row["phase"] == "compact" and row["condition"] == "compact":
        included = [slot["name"] for slot in (row.get("slots") or []) if slot.get("included")]
        omitted = [slot["name"] for slot in (row.get("slots") or []) if not slot.get("included")]
        parts.append(f"SLOTS {row['key']} in={included} out={omitted} prompt={row.get('prompt_tokens')} drop={row.get('dropped_blocks')}")
(EXP / "metrics/peek.txt").write_text("\n".join(parts), encoding="utf-8")
print("parts", len(parts))
