"""Count unique instructions without printing them."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"


def main() -> None:
    rows = [json.loads(line) for line in SFT.read_text(encoding="utf-8").splitlines() if line.strip()][:4000]
    unique = defaultdict(set)
    heads = Counter()
    for row in rows:
        key = f"{row.get('source')}|{row.get('task')}"
        unique[key].add(hashlib.sha256((row.get("instruction") or "").encode()).hexdigest())
        instruction = row.get("instruction") or ""
        heads[key + "|" + str(len(instruction))] += 1
    print(json.dumps({key: len(value) for key, value in unique.items()}, indent=2))
    print("length_counts", json.dumps({key: count for key, count in heads.items() if count > 20}, indent=2))


if __name__ == "__main__":
    main()
