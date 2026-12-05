"""Score completion, platform length, style, and repetition. Does not assign topic codes."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import CHAR_LIMITS, EVALUATOR_VERSION, assess
from host_finetune.voice_distance import style_distance

PROFILES = json.loads(
    (ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8")
)
STYLE = {"x": PROFILES["train_x"]["style"], "linkedin": PROFILES["train_linkedin"]["style"]}


def repetition_ratio(text: str) -> float:
    words = [word.casefold() for word in (text or "").split()]
    if len(words) < 12:
        return 0.0
    windows = [" ".join(words[index:index + 4]) for index in range(len(words) - 3)]
    counts = Counter(windows)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return round(repeated / len(windows), 4)


def load(name: str) -> list[dict]:
    path = EXP / "raw" / name
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def score_row(row: dict) -> dict:
    answer = row.get("answer") or ""
    scored = assess(row["medium"], answer, stop_reason=row.get("stop_reason") or "other", hit_ceiling=bool(row.get("hit_ceiling")))
    limit = CHAR_LIMITS.get(row["medium"])
    return {
        "name": row["name"],
        "stage": row["stage"],
        "key": row["key"],
        "medium": row["medium"],
        "seed": row["seed"],
        "subject": row.get("subject"),
        "finished": scored["finished"],
        "natural_eos": scored["natural_eos"],
        "characters": scored["characters"],
        "words": scored["words"],
        "platform_ok": scored["characters"] <= limit,
        "style": None if style_distance(answer, STYLE[row["medium"]]) is None else round(style_distance(answer, STYLE[row["medium"]]), 4),
        "repetition": repetition_ratio(answer),
        "stop_reason": row.get("stop_reason"),
        "evaluator": EVALUATOR_VERSION,
    }


def main() -> None:
    rows = []
    for name in ("panel_a_step735.jsonl", "generations_baseline.jsonl", "generations_screen.jsonl", "generations_full.jsonl"):
        rows.extend(score_row(row) for row in load(name))
    destination = EXP / "metrics/mechanical_scores.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("no rows")
        return
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"scored": len(rows), "evaluator": EVALUATOR_VERSION}))


if __name__ == "__main__":
    main()
