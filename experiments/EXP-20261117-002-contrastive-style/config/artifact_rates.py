"""Count surface cues in the saved pairs. Does not change labels."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PATTERNS = {
    "however": r"\bHowever\b",
    "additionally": r"\bAdditionally\b",
    "specifically": r"\bSpecifically\b",
    "overall": r"\bOverall\b",
    "it_is": r"\bIt is\b",
    "contraction": r"(?:n't|'re|'ve|'ll)\b",
    "so_line": r"(?:^|\n)\s*So\b",
    "first_i": r"\bI'm\b|\bI've\b|\bI'd\b|\bI\b",
    "emdash": "—",
    "ellipsis": "…",
}


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "CONTRASTIVE_PAIR_CANDIDATES.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    report = {}
    for name, pattern in PATTERNS.items():
        compiled = re.compile(pattern)
        report[name] = {
            "authentic_rows": sum(bool(compiled.search(row["authentic_text"])) for row in rows),
            "rewrite_rows": sum(bool(compiled.search(row["rewrite_text"])) for row in rows),
        }
    (EXP / "metrics/artifacts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
