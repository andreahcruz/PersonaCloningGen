import json
import re
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[A-Za-z0-9']+")
PATH = Path("experiments/EXP-20261203-001-independent-architecture-eval/raw/generations.jsonl")
with PATH.open(encoding="utf-8") as handle:
    for line in handle:
        row = json.loads(line)
        if row.get("medium") != "blog":
            continue
        words = WORD.findall(row.get("answer") or "")
        if not words:
            continue
        counts = Counter(word.casefold() for word in words)
        top, count = counts.most_common(1)[0]
        run = best = 1
        previous = None
        for word in words:
            folded = word.casefold()
            if folded == previous:
                run += 1
                best = max(best, run)
            else:
                previous = folded
                run = 1
        if count / len(words) > 0.15 or best >= 20:
            print(
                row["adapter"], row["arm"], row["key"],
                "top", top, count, "share", round(count / len(words), 3),
                "run", best, "finished", row.get("finished"),
                "stop", row.get("stop_reason"), "words", len(words),
            )
