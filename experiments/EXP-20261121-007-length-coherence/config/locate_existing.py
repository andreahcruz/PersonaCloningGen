"""Word and token positions of the already noted breaks in the four saved drafts."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORD = re.compile(r"[A-Za-z0-9']+")
MARKS = {
    "dear-revops": ["updated version of", "the short answer is no", "want more on scaling"],
    "dear-usage": ["key considerations include", "usage-based pricing can indeed work", "but there are exceptions"],
    "procurement": ["i recently met", "we closed a", "we lost the deal", "the bottom line"],
    "second-product": ["i invested in an early", "when to give up", "make sure your"],
}


def words(text: str) -> list[str]:
    return WORD.findall(text)


def find(text: str, needle: str) -> int | None:
    tokens = [item.lower() for item in words(text)]
    needle_tokens = [item.lower() for item in WORD.findall(needle)]
    for index in range(len(tokens) - len(needle_tokens) + 1):
        if tokens[index : index + len(needle_tokens)] == needle_tokens:
            return index
    return None


def main() -> None:
    base = {
        json.loads(line)["id"]: json.loads(line)
        for line in (ROOT / "experiments/EXP-20261121-006-base-vs-checkpoint250/raw/base_generations.jsonl").read_text(encoding="utf-8").splitlines()
    }
    ckpt = {
        json.loads(line)["id"]: json.loads(line)
        for line in (ROOT / "experiments/EXP-20261121-003-end-to-end-readiness/raw/production_generations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("id") in MARKS
    }
    report = {}
    for draft_id, needles in MARKS.items():
        report[draft_id] = {}
        for arm, row in (("base", base[draft_id]), ("checkpoint_250", ckpt[draft_id])):
            text = row["answer"]
            report[draft_id][arm] = {
                "words": len(words(text)),
                "tokens": row["generated_tokens_including_stop"],
                "marks": {needle: find(text, needle) for needle in needles},
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
