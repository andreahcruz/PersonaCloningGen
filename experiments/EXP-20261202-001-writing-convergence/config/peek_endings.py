"""Print generation endings and authentic-ending rates. Does not write training data."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORD = re.compile(r"[A-Za-z0-9']+")
GEN = ROOT / "experiments/EXP-20261201-007-writing-selection/raw/generations.jsonl"
JOINT = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"


def tail(text: str, n: int = 16) -> str:
    return " ".join((text or "").split()[-n:])


def main() -> None:
    print("--- generations arm A blog ---")
    for line in GEN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("medium") != "blog" or row.get("arm") != "A":
            continue
        answer = (row.get("answer") or "").rstrip()
        print(
            row["adapter"],
            row["key"],
            row["stop_reason"],
            "last",
            repr(answer[-40:]),
        )
    ends = Counter()
    n = 0
    paren = url = quote = md = period = 0
    for line in JOINT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "persona" or row.get("medium") != "blog":
            continue
        text = (row.get("output") or "").rstrip()
        n += 1
        last = text[-1:] if text else ""
        ends[last] += 1
        if text.endswith(")"):
            paren += 1
        if "http" in text[-80:].casefold() or "pic.twitter" in text[-80:].casefold():
            url += 1
        if text.endswith(('"', "”", "'")):
            quote += 1
        if text.endswith(("*", "_", "`")):
            md += 1
        if text.endswith((".", "!", "?")):
            period += 1
    print("--- authentic blog endings", n)
    print("period", period, "paren", paren, "url_tail", url, "quote", quote, "md", md)
    print("last char", ends.most_common(12))


if __name__ == "__main__":
    main()
