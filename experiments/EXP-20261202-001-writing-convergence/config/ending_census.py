"""Classify authentic blog endings. Prints counts and short tails only."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
PAREN = re.compile(r"\((?:note:|image|photo|chart|source|update)[^)]{0,80}\)$", re.I)
SIGN = re.compile(r"(?:\|\s*)?(?:ceo|founder|vp|cro|cmo|cto)\b", re.I)


def kind(text: str) -> str:
    raw = (text or "").rstrip()
    if not raw:
        return "empty"
    last = raw.splitlines()[-1].strip()
    if PAREN.search(raw):
        return "parenthetical_note"
    if raw.endswith(")"):
        return "other_paren"
    if raw.endswith((".", "!", "?")):
        return "terminal"
    if raw.endswith(("\"", "”", "’")):
        return "closed_quote"
    if "http" in last.casefold() or last.casefold().startswith("pic."):
        return "url_line"
    if last.casefold().startswith("image "):
        return "image_credit"
    if raw.endswith(":"):
        return "colon"
    if raw.endswith((",", ";", "—", "–", "-")):
        return "mid_punct"
    if SIGN.search(last) and len(last.split()) <= 12:
        return "signature"
    if len(last.split()) <= 8 and not any(ch in last for ch in ".!?"):
        return "short_unpunctuated_line"
    return "letter_ending"


def main() -> None:
    counts = Counter()
    examples: dict[str, list[str]] = {}
    for line in JOINT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "persona" or row.get("medium") != "blog":
            continue
        label = kind(row.get("output") or "")
        counts[label] += 1
        bucket = examples.setdefault(label, [])
        if len(bucket) < 3:
            tail = " ".join((row.get("output") or "").split()[-14:])
            bucket.append(tail[:160])
    print(dict(counts))
    for label, tails in examples.items():
        print("##", label)
        for item in tails:
            print(" -", item)


if __name__ == "__main__":
    main()
