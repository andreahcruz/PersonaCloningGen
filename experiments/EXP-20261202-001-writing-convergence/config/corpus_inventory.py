"""Count eligible admitted social and blog documents. Does not read reserved bodies."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
WORD = re.compile(r"[A-Za-z0-9']+")
URL = re.compile(r"https?://\S+|pic\.twitter\.com/\S+", re.I)


def holdout(group_id: str) -> bool:
    if not group_id:
        return False
    return int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % 40 == 0


def words(text: str) -> int:
    return len(WORD.findall(URL.sub(" ", text or "")))


def main() -> None:
    frozen = set()
    with TOPICS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
                frozen.add(str(row["group_id"]))
    counts = Counter()
    eligible = Counter()
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source = row.get("source")
            counts[f"all:{source}:{row.get('split')}"] += 1
            if row.get("split") != "train" or source not in {"x", "linkedin", "blog"}:
                continue
            group = str(row.get("group_id") or "")
            if group in frozen:
                counts[f"frozen:{source}"] += 1
                continue
            if holdout(group):
                counts[f"holdout:{source}"] += 1
                continue
            floor = 80 if source == "blog" else 40 if source == "linkedin" else 12
            if words(row.get("body") or "") < floor:
                counts[f"short:{source}"] += 1
                continue
            eligible[source] += 1
    report = {
        "frozen_groups": len(frozen),
        "eligible_train": dict(eligible),
        "filters": dict(counts),
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/corpus_inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
