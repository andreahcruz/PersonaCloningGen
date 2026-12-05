"""Look for trivial differences between authentic passages and rewrites."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OPENING_RE = re.compile(r"^(?:in (?:conclusion|summary)|overall|it is important|this passage|the author)\b", re.I)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "CONTRASTIVE_PAIR_CANDIDATES.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    suitable = [row for row in rows if row["label"] == "SUITABLE_CANDIDATE"]
    openings = Counter(" ".join(row["rewrite_text"].lower().split()[:6]) for row in rows)
    report = {
        "n": len(rows),
        "suitable": len(suitable),
        "median_word_ratio_all": median([row["word_ratio"] for row in rows]),
        "median_word_ratio_suitable": median([row["word_ratio"] for row in suitable]),
        "mean_shared_run": None if not rows else sum(row["shared_run"] for row in rows) / len(rows),
        "mean_abs_negation_diff": None if not rows else sum(abs(row["negation_diff"]) for row in rows) / len(rows),
        "rewrite_opening_boilerplate": sum(bool(OPENING_RE.search(row["rewrite_text"].strip())) for row in rows),
        "most_common_openings": openings.most_common(8),
        "max_opening_share": 0 if not rows else openings.most_common(1)[0][1] / len(rows),
        "medium_word_ratio": {},
    }
    for medium in ("blog", "linkedin", "x"):
        subset = [row["word_ratio"] for row in rows if row["medium"] == medium]
        report["medium_word_ratio"][medium] = {"n": len(subset), "median": median(subset)}
    (EXP / "metrics/shortcuts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
