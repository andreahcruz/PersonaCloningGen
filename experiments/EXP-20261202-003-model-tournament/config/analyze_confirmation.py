"""Confirmation breakdowns. Reads scored rows only."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "metrics/scored_generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    confirm = [row for row in rows if row["stage"] == "confirmation" and row["template"] == "direct"]
    by_family = defaultdict(list)
    for row in confirm:
        by_family[(row["name"], row["frequency"], row["topic_family"], row["medium"])].append(row)
    print("FAMILY")
    for key, group in sorted(by_family.items()):
        finished = [row for row in group if row["finished"]]
        print(json.dumps({
            "name": key[0], "frequency": key[1], "family": key[2], "medium": key[3],
            "finished": sum(row["finished"] for row in group),
            "topic": sum(row["topic_hit"] for row in group),
            "platform": sum(row["platform_ok"] for row in group),
            "style": mean([row["style"] for row in finished]),
        }))
    print("PAIRS")
    cells = defaultdict(dict)
    for row in confirm:
        cells[(row["key"])][row["name"]] = row
    names = ["pass2", "ileave3632", "epoch1816", "dpo735"]
    for left, right in (("ileave3632", "pass2"), ("dpo735", "pass2"), ("dpo735", "ileave3632"), ("epoch1816", "pass2")):
        for medium in ("blog", "x", "linkedin"):
            both_finished = 0
            left_closer = 0
            left_only = 0
            right_only = 0
            n = 0
            for key, group in cells.items():
                if left not in group or right not in group or group[left]["medium"] != medium:
                    continue
                n += 1
                a, b = group[left], group[right]
                if a["finished"] and not b["finished"]:
                    left_only += 1
                elif b["finished"] and not a["finished"]:
                    right_only += 1
                elif a["finished"] and b["finished"] and a["style"] is not None and b["style"] is not None:
                    both_finished += 1
                    if a["style"] < b["style"]:
                        left_closer += 1
            print(json.dumps({"left": left, "right": right, "medium": medium, "n": n, "left_only_finished": left_only, "right_only_finished": right_only, "both_finished": both_finished, "left_closer_style": left_closer}))


if __name__ == "__main__":
    main()
