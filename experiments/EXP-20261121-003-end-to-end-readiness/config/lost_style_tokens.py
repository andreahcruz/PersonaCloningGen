"""Print content tokens the four rewrites dropped. Does not write a training file."""
import json
import re
from pathlib import Path

STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "that", "this",
    "is", "are", "was", "be", "it", "as", "at", "by", "from", "you", "your", "i", "we",
}
SOURCE = Path(__file__).resolve().parents[2] / "EXP-20261121-002-pipeline-consolidation" / "raw" / "style_pairs.jsonl"


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", (text or "").lower())


def main() -> None:
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        rewrite = (row.get("model_rewrite") or {}).get("text")
        if not rewrite:
            continue
        missing = []
        have = set(words(rewrite))
        for token in words(row["target"]):
            if token in STOP or len(token) <= 4 or token in have or token in missing:
                continue
            missing.append(token)
        print(row["id"])
        print(" ".join(missing))


if __name__ == "__main__":
    main()
