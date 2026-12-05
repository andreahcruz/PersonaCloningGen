"""Paired completion and platform rates for saved arms. Topic codes stay out of this file."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def load() -> dict[tuple, dict]:
    rows = {}
    with (EXP / "INDEPENDENT_EVALUATION_RESULTS.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows[(row["model_id"], row["architecture_id"], row["request_id"])] = row
    return rows


def truthy(value: str) -> bool:
    return value in {"True", "true", "1"}


def exact_two_sided(successes: int, trials: int) -> float | None:
    if trials == 0:
        return None
    def term(k: int) -> float:
        return math.comb(trials, k) / (2 ** trials)
    observed = term(successes)
    total = sum(term(k) for k in range(trials + 1) if term(k) <= observed + 1e-15)
    return round(min(1.0, total), 4)


def compare(rows: dict, left: tuple, right: tuple, field: str) -> dict:
    keys = sorted({key for (adapter, arm, key) in rows if (adapter, arm) in {left, right}})
    both = []
    for key in keys:
        a = rows.get((*left, key))
        b = rows.get((*right, key))
        if a and b and a["medium"] == b["medium"]:
            both.append((key, a, b))
    by_medium = {}
    for medium in ("blog", "x", "linkedin"):
        pairs = [(key, a, b) for key, a, b in both if a["medium"] == medium]
        only_right = sum(1 for _key, a, b in pairs if truthy(b[field]) and not truthy(a[field]))
        only_left = sum(1 for _key, a, b in pairs if truthy(a[field]) and not truthy(b[field]))
        by_medium[medium] = {
            "n": len(pairs),
            "left": sum(1 for _key, a, _b in pairs if truthy(a[field])),
            "right": sum(1 for _key, _a, b in pairs if truthy(b[field])),
            "only_left": only_left,
            "only_right": only_right,
            "exact_p": exact_two_sided(only_right, only_left + only_right),
        }
    return by_medium


def main() -> None:
    rows = load()
    report = {
        "finished_baseA_vs_pass2B": compare(rows, ("base", "A"), ("pass2", "B"), "finished"),
        "platform_baseA_vs_pass2B": compare(rows, ("base", "A"), ("pass2", "B"), "platform_ok"),
        "finished_pass2B_vs_pass2D_subset": compare(rows, ("pass2", "B"), ("pass2", "D"), "finished"),
    }
    (EXP / "metrics/paired_mechanical.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
