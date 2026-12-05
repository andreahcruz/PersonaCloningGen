"""Freeze development blog prompts and record title overlap. Does not generate."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PROMPTS = [
    "Why a startup should raise prices after it finds a repeatable sales motion",
    "What a founder should do in the first month after missing the quarterly forecast",
    "How to decide whether a second product is a distraction",
    "What changes when a software company crosses ten million dollars in annual revenue",
    "Why many early sales hires fail and what to change before hiring the next one",
    "How a founder should answer a customer who wants a feature the roadmap does not include",
    "What to tell the board when net revenue retention falls below one hundred percent",
    "Why a vertical software company should stay narrow longer than the team wants",
]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def main() -> None:
    titles = []
    with (EXP / "BLOG_COVERAGE_MANIFEST.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            titles.append(json.loads(line)["title"] or "")
    rows = []
    for index, prompt in enumerate(PROMPTS):
        left = words(prompt)
        best = 0.0
        match = ""
        for title in titles:
            right = words(title)
            if not left or not right:
                continue
            score = len(left & right) / len(left)
            if score > best:
                best = score
                match = title
        rows.append({
            "id": f"dev_blog_{index + 1:02d}",
            "topic": prompt,
            "instruction": f"Write a blog post in the style of Jason Lemkin about: {prompt}",
            "seed": 7100 + index * 20,
            "max_new_tokens": 2008,
            "best_title_word_overlap": round(best, 4),
            "closest_training_title": match,
        })
    if any(row["best_title_word_overlap"] >= 0.8 for row in rows):
        raise RuntimeError(rows)
    path = EXP / "config/development_prompts.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
