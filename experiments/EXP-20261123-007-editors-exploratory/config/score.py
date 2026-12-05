"""October style and perspective on the short screen. The functions are not modified."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import (
    PERSPECTIVE_FEATURE_NAMES,
    load_reference_texts,
    reference_profile,
    style_distance,
)

EXP = Path(__file__).resolve().parents[1]
DIGIT_RE = re.compile(r"\d+")


def main() -> None:
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    rows = []
    for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = row["text"]
        title_digits = set(DIGIT_RE.findall(row["title"].replace(",", "")))
        new_digits = sorted(set(DIGIT_RE.findall(text.replace(",", ""))) - title_digits)
        rows.append({
            "arm": row["arm"],
            "prompt_id": row["prompt_id"],
            "style": style_distance(text, style),
            "perspective": style_distance(text, perspective),
            "words": len(text.split()),
            "completed": text.rstrip().endswith((".", "?", "!")),
            "new_digit_count": len(new_digits),
        })
    (EXP / "metrics" / "screen_scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    arms = {}
    for row in rows:
        bucket = arms.setdefault(row["arm"], [])
        bucket.append(row)
    for arm, items in arms.items():
        count = len(items)
        print(arm, {
            "style": round(sum(item["style"] or 0 for item in items) / count, 3),
            "perspective": round(sum(item["perspective"] or 0 for item in items) / count, 3),
            "words": round(sum(item["words"] for item in items) / count, 1),
            "new_digits": round(sum(item["new_digit_count"] for item in items) / count, 2),
        })


if __name__ == "__main__":
    main()
