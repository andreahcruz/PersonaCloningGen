"""Write short excerpts for the qualitative read. Does not change scores."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
WANTED = {
    ("pass2", "blog-a", "A"),
    ("joint-120", "blog-a", "A"),
    ("pass2", "blog-d", "A"),
    ("joint-120", "blog-d", "A"),
    ("pass2", "blog-e", "A"),
    ("joint-120", "blog-e", "A"),
    ("pass2", "arch-blog", "B"),
    ("joint-120", "arch-blog", "B"),
    ("pass2", "arch-x", "A"),
    ("pass2", "arch-x", "B"),
    ("joint-120", "arch-x", "A"),
    ("joint-120", "arch-x", "B"),
    ("joint-120", "arch-x", "C"),
    ("pass2", "arch-li", "A"),
    ("pass2", "arch-li", "B"),
    ("joint-120", "arch-li", "B"),
    ("joint-60", "blog-a", "A"),
    ("joint-180", "blog-a", "A"),
}


def clip(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text.strip()
    return " ".join(words[:limit]).strip() + "\n...\n" + " ".join(words[-40:]).strip()


def main() -> None:
    parts = []
    for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["adapter"], row["key"], row["arm"])
        if key not in WANTED:
            continue
        parts.append(f"## {row['adapter']} {row['key']} {row['arm']} words={len(row['answer'].split())} stop={row['stop_reason']}\n")
        parts.append(clip(row["answer"], 220))
        parts.append("\n")
    (EXP / "metrics/excerpts.md").write_text("\n".join(parts), encoding="utf-8")
    print(len(parts))


if __name__ == "__main__":
    main()
