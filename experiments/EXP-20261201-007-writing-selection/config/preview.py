"""Print one line per draft. Does not rescore the saved metrics."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    rows = json.loads((EXP / "metrics/scored.json").read_text(encoding="utf-8"))
    generations = {}
    for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            generations[(row["adapter"], row["key"], row["arm"])] = row["answer"]
    for row in rows:
        answer = generations[(row["adapter"], row["key"], row["arm"])]
        tail = answer.rstrip()[-12:].replace("\n", " ")
        print(
            f"{row['adapter']:10} {row['key']:10} {row['arm']:2} words={row['words']:5} "
            f"chars={row['characters']:5} stop={row['stop_reason']:7} done={str(row['completed']):5} "
            f"style={row['style_distance']} end={tail!r}"
        )


if __name__ == "__main__":
    main()
