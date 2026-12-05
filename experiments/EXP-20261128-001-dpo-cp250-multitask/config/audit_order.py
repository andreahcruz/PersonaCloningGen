"""Check whether the trainer's first 4000 rows match the eligible filter."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"


def main() -> None:
    rows = [json.loads(line) for line in SFT.read_text(encoding="utf-8").splitlines() if line.strip()]
    train = rows[:4000]
    hold = rows[4000:]
    def label(row):
        return f"{row.get('source')}|{row.get('split')}|{row.get('admission')}|{row.get('task')}"
    print("hold", dict(Counter(label(row) for row in hold)))
    print("train_ineligible", dict(Counter(label(row) for row in train if not (row.get("split") == "train" and row.get("admission") == "admitted"))))
    print("hold_eligible", sum(1 for row in hold if row.get("split") == "train" and row.get("admission") == "admitted"))
    # continuation input is the permitted prefix; do not print it
    sample = next(row for row in train if row.get("task") == "continuation")
    print("continuation_input_chars", len(sample.get("input") or ""))
    print("continuation_output_chars", len(sample.get("output") or ""))
    print("continuation_instruction_has_input", (sample.get("input") or "") in (sample.get("instruction") or ""))
    opening = next(row for row in train if row.get("task") == "opening")
    print("opening_input_chars", len(opening.get("input") or ""))
    article = next(row for row in train if row.get("task") == "complete_article")
    print("article_input_chars", len(article.get("input") or ""))
    short = next(row for row in train if row.get("source") == "x")
    print("x_input_chars", len(short.get("input") or ""))
    linkedin = next(row for row in train if row.get("source") == "linkedin")
    print("linkedin_input_chars", len(linkedin.get("input") or ""))
    print("span_keys", sorted({key for row in train if isinstance(row.get("span"), dict) for key in row["span"]}))


if __name__ == "__main__":
    main()
