"""Apply the reading labels to the rows that the number check left open."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PATH = EXP / "metrics" / "statement_labels.jsonl"
NEUTRAL = {
    4, 5, 18, 19, 20, 31, 32, 33, 42, 43, 44, 50, 51, 57, 61, 62, 63, 67, 68,
    74, 77, 79, 82, 87, 88, 92, 93, 96, 98,
}
INCORRECT = {45, 48, 49, 54, 56, 58, 69, 72, 75, 76, 80, 85, 86, 90, 97, 99}
REASONS = {
    "neutral": "reading_kept_the_claim",
    "incorrect": "reading_changed_or_dropped_the_claim",
    "uncertain": "reading_could_not_establish_equivalence",
}


def main() -> None:
    rows = [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    reading_index = 0
    for row in rows:
        if row["label"] != "needs_reading":
            continue
        if reading_index in NEUTRAL:
            row["label"] = "neutral"
        elif reading_index in INCORRECT:
            row["label"] = "incorrect"
        else:
            row["label"] = "uncertain"
        row["reason"] = REASONS[row["label"]]
        row["reading_index"] = reading_index
        reading_index += 1
    PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    counts = {}
    for row in rows:
        bucket = counts.setdefault(row["method"], {})
        bucket[row["label"]] = bucket.get(row["label"], 0) + 1
    for method, bucket in counts.items():
        total = sum(bucket.values())
        neutral = bucket.get("neutral", 0)
        print(method, "n", total, "neutral", neutral, bucket)


if __name__ == "__main__":
    main()
