"""Show how complete-article targets end. Read-only."""
import json
import re
from collections import Counter
from pathlib import Path

END = re.compile(r"[.!?\"']\s*$")
rows = []
path = Path("experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl")
with path.open(encoding="utf-8") as handle:
    for index, line in enumerate(handle):
        if index >= 4000:
            break
        rows.append(json.loads(line))
bad = [row for row in rows if row["task"] == "complete_article" and not END.search((row["output"] or "").rstrip())]
tails = Counter((row["output"] or "").rstrip()[-1:] for row in bad)
print(json.dumps({"complete": sum(row["task"] == "complete_article" for row in rows), "no_sentence_end": len(bad), "last_char": tails.most_common(12)}, indent=2))
for row in bad[:6]:
    print("---")
    print((row["output"] or "").rstrip()[-100:].replace("\n", " | "))
