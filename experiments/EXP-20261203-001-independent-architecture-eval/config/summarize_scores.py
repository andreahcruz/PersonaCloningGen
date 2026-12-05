"""Print mechanical rates. Does not assign topic codes."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def truthy(value: str) -> bool:
    return value in {"True", "true", "1"}


def main() -> None:
    path = EXP / "INDEPENDENT_EVALUATION_RESULTS.csv"
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            groups[(row["model_id"], row["architecture_id"], row["medium"])].append(row)
    report = {}
    for key, rows in sorted(groups.items()):
        finished = sum(1 for row in rows if truthy(row["finished"]))
        platform = sum(1 for row in rows if truthy(row["platform_ok"]))
        reasons = {}
        for row in rows:
            reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
        styles = [float(row["style_distance"]) for row in rows if row["style_distance"] not in {"", "None"}]
        report["|".join(key)] = {
            "n": len(rows),
            "finished": finished,
            "platform_ok": platform,
            "reasons": reasons,
            "style_mean": round(sum(styles) / len(styles), 4) if styles else None,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
