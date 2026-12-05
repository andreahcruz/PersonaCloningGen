"""Deterministic Alternative A order. Same 4,000 rows, no new text."""
from __future__ import annotations

import json
from pathlib import Path

CONTROL = Path(
    "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
)
CONTROL_SHA = "ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922"
PURE_QUOTAS = {"article": 20, "opening": 50, "continuation": 37, "x": 43, "linkedin": 18}
STAGE1_ARTICLES = 1280
STAGE1_TOKENS = 1651328
TOTAL_SUPERVISED = 2986457


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def label(row: dict) -> str:
    if row["task"] == "complete_short":
        if row["source"] not in {"x", "linkedin"}:
            raise ValueError(row["source"])
        return row["source"]
    if row["task"] == "complete_article":
        return "article"
    if row["task"] in {"opening", "continuation"}:
        return row["task"]
    raise ValueError(row["task"])


def pure_sequence() -> list[str]:
    remaining = dict(PURE_QUOTAS)
    sequence = []
    while sum(remaining.values()):
        task = max(
            (name for name, count in remaining.items() if count),
            key=lambda name: (remaining[name] / PURE_QUOTAS[name], remaining[name]),
        )
        remaining[task] -= 1
        sequence.append(task)
    return sequence


def stage2_plan() -> list[tuple[str, tuple[str, ...]]]:
    """170 windows. Mixed windows sit after the 56th and 112th pure steps."""
    steps = []
    seen = 0
    for task in pure_sequence():
        steps.append(("pure", (task,) * 16))
        seen += 1
        if seen == 56:
            steps.append(("mixed", tuple((["continuation", "continuation", "x", "linkedin"]) * 4)))
        if seen == 112:
            steps.append(("mixed", tuple((["x", "linkedin"]) * 8)))
    if len(steps) != 170 or seen != 168:
        raise RuntimeError((len(steps), seen))
    return steps


def order_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    if len(rows) != 4016:
        raise RuntimeError(len(rows))
    train, validation = rows[:4000], rows[4000:]
    if any(row.get("split") != "validation" for row in validation):
        raise RuntimeError("validation tail changed")
    buckets = {name: [] for name in ("article", "opening", "continuation", "x", "linkedin")}
    for row in train:
        buckets[label(row)].append(row)
    expected = {"article": 1600, "opening": 800, "continuation": 600, "x": 700, "linkedin": 300}
    if {name: len(items) for name, items in buckets.items()} != expected:
        raise RuntimeError({name: len(items) for name, items in buckets.items()})
    stage1 = buckets["article"][:STAGE1_ARTICLES]
    queues = {
        "article": buckets["article"][STAGE1_ARTICLES:],
        "opening": buckets["opening"],
        "continuation": buckets["continuation"],
        "x": buckets["x"],
        "linkedin": buckets["linkedin"],
    }
    ordered = list(stage1)
    schedule = []
    for index, row in enumerate(stage1):
        if index % 16 == 0:
            schedule.append({"step": index // 16 + 1, "kind": "stage1", "formats": ["article"] * 16, "ids": [], "supervised_tokens": 0})
        schedule[-1]["ids"].append(row["id"])
        schedule[-1]["supervised_tokens"] += row["supervised_tokens"]
    for offset, (kind, formats) in enumerate(stage2_plan(), start=81):
        window = []
        for name in formats:
            if not queues[name]:
                raise RuntimeError((offset, name))
            window.append(queues[name].pop(0))
        ordered.extend(window)
        schedule.append({
            "step": offset,
            "kind": kind,
            "formats": list(formats),
            "ids": [row["id"] for row in window],
            "supervised_tokens": sum(row["supervised_tokens"] for row in window),
        })
    if any(queues.values()):
        raise RuntimeError({name: len(items) for name, items in queues.items()})
    if sum(row["supervised_tokens"] for row in stage1) != STAGE1_TOKENS:
        raise RuntimeError(sum(row["supervised_tokens"] for row in stage1))
    if sum(row["supervised_tokens"] for row in ordered) != TOTAL_SUPERVISED:
        raise RuntimeError(sum(row["supervised_tokens"] for row in ordered))
    if sorted(row["id"] for row in ordered) != sorted(row["id"] for row in train):
        raise RuntimeError("row identity changed")
    by_id = {row["id"]: row for row in train}
    if any(ordered_row != by_id[ordered_row["id"]] for ordered_row in ordered):
        raise RuntimeError("a target or label changed")
    if len(schedule) != 250 or [step["step"] for step in schedule] != list(range(1, 251)):
        raise RuntimeError("step index is not 1..250")
    return ordered + validation, schedule
