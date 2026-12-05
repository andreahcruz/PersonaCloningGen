"""Alternative A reorders the frozen 4,000 rows and does not change their text."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "experiments/EXP-20261114-003-staged-schedule/config"
sys.path.insert(0, str(CONFIG))

import schedule


def test_rotation_preserves_every_target():
    rows = schedule.read_jsonl(REPO / schedule.CONTROL)
    ordered, steps = schedule.order_rows(rows)
    assert len(ordered) == 4016
    assert ordered[4000:] == rows[4000:]
    assert [row["id"] for row in ordered[:1280]] == [row["id"] for row in rows[:4000] if schedule.label(row) == "article"][:1280]
    assert sum(row["supervised_tokens"] for row in ordered[:1280]) == 1651328
    assert sum(row["supervised_tokens"] for row in ordered[:4000]) == 2986457
    assert sorted(json.dumps(row, sort_keys=True) for row in ordered[:4000]) == sorted(
        json.dumps(row, sort_keys=True) for row in rows[:4000]
    )
    assert [step["step"] for step in steps] == list(range(1, 251))
    assert all(step["formats"] == ["article"] * 16 for step in steps[:80])
    pure = [step["formats"][0] for step in steps[80:] if step["kind"] == "pure"]
    assert pure[:16] == [
        "opening", "x", "continuation", "article", "linkedin", "opening", "x", "continuation",
        "opening", "x", "article", "continuation", "linkedin", "opening", "x", "opening",
    ]
    assert pure[-8:] == ["linkedin", "continuation", "article", "x", "opening", "continuation", "x", "opening"]
    mixed = [step for step in steps if step["kind"] == "mixed"]
    assert [step["step"] for step in mixed] == [80 + 56 + 1, 80 + 112 + 2]
    assert mixed[0]["formats"] == (["continuation", "continuation", "x", "linkedin"] * 4)
    assert mixed[1]["formats"] == (["x", "linkedin"] * 8)
    counts = {}
    for step in steps:
        for name in step["formats"]:
            counts[name] = counts.get(name, 0) + 1
    assert counts == {"article": 1600, "opening": 800, "continuation": 600, "x": 700, "linkedin": 300}
    assert max(
        sum(1 for _ in group)
        for group in _runs(step["formats"][0] for step in steps[80:] if step["kind"] == "pure")
    ) == 1


def _runs(items):
    previous = None
    current = []
    for item in items:
        if item == previous:
            current.append(item)
        else:
            if current:
                yield current
            current = [item]
            previous = item
    if current:
        yield current
