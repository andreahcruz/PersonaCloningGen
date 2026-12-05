"""Print fact-probe answers for the grounded report. Does not rescore."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def clip(text: str, limit: int = 500) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + " ..."


def main() -> None:
    for line in (EXP / "raw/fact_probe.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        print("=" * 12, row["adapter"], row["key"], "pass" if row["passes"] else "fail", "words", row["words"])
        print("need", row["need"], "forbid", row["forbid"], "extra", row["unsupported_values"])
        print(clip(row["answer"]))


if __name__ == "__main__":
    main()
