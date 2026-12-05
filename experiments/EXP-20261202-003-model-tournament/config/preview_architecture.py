"""Print short previews of selected architecture drafts. Does not score."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
WANTED = {
    ("pass2", "A", "s-founder-blog"),
    ("pass2", "B", "s-founder-blog"),
    ("pass2", "A", "s-retention-blog"),
    ("pass2", "B", "s-retention-blog"),
    ("pass2", "I", "s-founder-x"),
    ("pass2", "A", "s-founder-x"),
    ("dpo735", "A", "s-founder-linkedin"),
    ("dpo735", "B", "s-founder-linkedin"),
    ("dpo735", "A", "s-retention-linkedin"),
    ("dpo735", "B", "s-retention-linkedin"),
    ("dpo735", "D", "s-founder-blog"),
    ("dpo735", "A", "s-retention-x"),
    ("dpo735", "B", "s-retention-x"),
}


def clip(text: str, limit: int = 700) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit] + " ..."


def main() -> None:
    for line in (EXP / "raw/architecture_generations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row.get("adapter"), row.get("arm"), row.get("key"))
        if key not in WANTED:
            continue
        answer = row.get("answer") or ""
        print("=" * 20)
        print(key, "chars", len(answer), "words", len(answer.split()))
        print(clip(answer))
        print("--- end ---")
        print(clip(answer[-400:], 400))


if __name__ == "__main__":
    main()
