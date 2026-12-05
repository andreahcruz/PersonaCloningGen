"""Flag generated 8-word windows that also occur in the training curriculum.

The report stores counts and the overlapping window, not the source document.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
CURRICULUM = ROOT / "experiments/EXP-20261202-001-writing-convergence/raw/coverage_curriculum.jsonl"
WORD = re.compile(r"[A-Za-z0-9']+")


def windows(text: str) -> list[str]:
    words = [word.casefold() for word in WORD.findall(text or "")]
    return [" ".join(words[index:index + 8]) for index in range(max(0, len(words) - 7))]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    seen = set()
    with CURRICULUM.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for window in windows(row.get("output") or ""):
                seen.add(digest(window))
    hits = []
    path = EXP / "raw/generations.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            matched = [window for window in windows(row.get("answer") or "") if digest(window) in seen]
            if matched:
                hits.append({
                    "name": row["name"], "template": row["template"], "key": row["key"],
                    "medium": row["medium"], "matches": len(matched), "example": matched[0][:160],
                })
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/copy_hits.json").write_text(json.dumps({"curriculum_windows": len(seen), "generations_with_a_hit": len(hits), "hits": hits}, indent=2), encoding="utf-8")
    print(json.dumps({"windows": len(seen), "hits": len(hits)}))


if __name__ == "__main__":
    main()
