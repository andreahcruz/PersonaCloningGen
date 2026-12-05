"""Measure whether answers follow the oracle sentence rather than a distractor."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def words(text: str) -> set[str]:
    return {token.strip(".,;:").lower() for token in text.split() if len(token.strip(".,;:")) > 3}


def main() -> None:
    examples = {row["id"]: row for row in (json.loads(line) for line in (EXP / "raw" / "examples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    rows = [json.loads(line) for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {}
    for arm in ("checkpoint250", "raft"):
        subset = [row for row in rows if row["arm"] == arm]
        oracle_hits, distractor_hits = [], []
        for row in subset:
            example = examples[row["id"]]
            output = words(row["output"])
            oracle = words(example["oracle"])
            slots = [line.split("] ", 1)[1] for line in example["prompt"].splitlines() if line.startswith("[")]
            distractors = [text for index, text in enumerate(slots, start=1) if index != example["oracle_slot"]]
            distractor = set().union(*(words(text) for text in distractors))
            oracle_hits.append(len(output & oracle) / max(1, len(oracle)))
            distractor_hits.append(len(output & distractor) / max(1, len(distractor)))
        summary[arm] = {
            "oracle_word_overlap": round(sum(oracle_hits) / len(oracle_hits), 3),
            "distractor_word_overlap": round(sum(distractor_hits) / len(distractor_hits), 3),
            "n": len(subset),
        }
        print(arm, summary[arm])
    (EXP / "metrics" / "evidence.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
