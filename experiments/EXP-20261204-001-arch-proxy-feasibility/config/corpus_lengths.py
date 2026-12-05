"""Count admitted rows by the source field and token length."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
EXP = Path(__file__).resolve().parents[1]


def percentiles(values: list[int]) -> dict:
    ordered = sorted(values)
    def pick(q: float) -> int:
        index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        return ordered[index]
    return {"n": len(ordered), "min": ordered[0], "p50": pick(0.5), "p90": pick(0.9), "max": ordered[-1]}


def main() -> None:
    counts = Counter()
    tokens = defaultdict(list)
    supervised = defaultdict(list)
    reasons = Counter()
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row.get("split"), row.get("source"), row.get("source_file"))
            counts[key] += 1
            if row.get("split") == "train":
                tokens[row.get("source")].append(int(row.get("tokens") or 0))
                supervised[row.get("source")].append(int(row.get("supervised_tokens") or 0))
            for reason in row.get("reasons") or []:
                reasons[reason] += 1
    report = {
        "counts": {f"{a}|{b}|{c}": n for (a, b, c), n in sorted(counts.items())},
        "train_tokens": {name: percentiles(values) for name, values in tokens.items()},
        "train_supervised": {name: percentiles(values) for name, values in supervised.items()},
        "reasons": reasons.most_common(),
    }
    path = EXP / "metrics/corpus_lengths.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
