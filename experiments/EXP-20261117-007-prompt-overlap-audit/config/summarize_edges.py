"""Print the unrecoverable rows and a few title-phrase examples."""
import json
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (EXP / "raw/overlap_classified.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
print("UNRECOVERABLE")
for row in rows:
    if "prompt_target_overlap" in row["ledger_reasons"] and not row["recoverable"]:
        print(row["id"], row["ledger_reasons"], row["blocking_reasons"], row["cause"], (row["title"] or "")[:110])
print("INSIDE")
shown = 0
for row in rows:
    if row["cause"] == "title_phrase_inside_body" and row["recoverable"]:
        print(row["id"], "words", row["body_words"], "line:", row["first_line"][:160])
        print("  title:", (row["title"] or "")[:160])
        shown += 1
        if shown == 6:
            break
families = defaultdict(list)
for row in rows:
    if row["recoverable"]:
        families[row["group_id"]].append(row["id"])
multi = {key: value for key, value in families.items() if len(value) > 1}
print("multi_family", len(multi))
for key, value in list(multi.items())[:8]:
    print(key, value)
