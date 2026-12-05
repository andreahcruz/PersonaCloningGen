"""Score saved generations with completion-assessment.v2. Does not replace historical files."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import CHAR_LIMITS, EVALUATOR_VERSION, assess
from host_finetune.voice_distance import style_distance

PROFILES = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
STYLE = {
    "blog": PROFILES["train_blog_excluding_panel"]["style"],
    "dear_saastr": PROFILES["train_blog_excluding_panel"]["style"],
    "opening": PROFILES["train_blog_excluding_panel"]["style"],
    "continuation": PROFILES["train_blog_excluding_panel"]["style"],
    "qa": PROFILES["train_blog_excluding_panel"]["style"],
    "x": PROFILES["train_x"]["style"],
    "linkedin": PROFILES["train_linkedin"]["style"],
}
WORD = re.compile(r"[A-Za-z0-9']+")
NUMBER = re.compile(r"\$\d|\d+(?:\.\d+)?%|\b\d{4}\b")


def topic_hit(text: str, groups: list[list[str]]) -> bool:
    folded = (text or "").casefold()
    return all(any(term.casefold() in folded for term in group) for group in groups)


def repetition_ratio(text: str) -> float:
    words = [word.casefold() for word in WORD.findall(text or "")]
    if len(words) < 12:
        return 0.0
    windows = [" ".join(words[index:index + 4]) for index in range(len(words) - 3)]
    counts = Counter(windows)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return round(repeated / len(windows), 4)


def load_rows() -> list[dict]:
    path = EXP / "raw/generations.jsonl"
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def score_row(row: dict) -> dict:
    medium = row["medium"]
    answer = row.get("answer") or ""
    scored = assess(medium, answer, stop_reason=row.get("stop_reason") or "other", hit_ceiling=bool(row.get("hit_ceiling")))
    distance = style_distance(answer, STYLE.get(medium))
    limit = CHAR_LIMITS.get(medium)
    platform_ok = True if limit is None else scored["characters"] <= limit
    return {
        "name": row["name"],
        "template": row["template"],
        "stage": row["stage"],
        "key": row["key"],
        "medium": medium,
        "seed": row["seed"],
        "topic_family": row.get("topic_family"),
        "frequency": row.get("frequency"),
        "breadth": row.get("breadth"),
        "finished": scored["finished"],
        "reason": scored["reason"],
        "natural_eos": scored["natural_eos"],
        "words": scored["words"],
        "characters": scored["characters"],
        "platform_ok": platform_ok,
        "style": None if distance is None else round(distance, 3),
        "topic_hit": topic_hit(answer, row.get("topic_groups") or []),
        "repetition": repetition_ratio(answer),
        "number_tokens": len(NUMBER.findall(answer)),
        "evaluator": EVALUATOR_VERSION,
    }


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def main() -> None:
    if EVALUATOR_VERSION != "completion-assessment.v2":
        raise SystemExit("scorer is not v2")
    scored = [score_row(row) for row in load_rows()]
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/scored_generations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    groups = defaultdict(list)
    for row in scored:
        groups[(row["stage"], row["name"], row["template"], row["medium"])].append(row)
    summary = []
    for key, rows in sorted(groups.items()):
        finished = [row for row in rows if row["finished"]]
        summary.append({
            "stage": key[0],
            "name": key[1],
            "template": key[2],
            "medium": key[3],
            "n": len(rows),
            "finished": len(finished),
            "platform_ok": sum(bool(row["platform_ok"]) for row in rows),
            "topic_hits": sum(bool(row["topic_hit"]) for row in rows),
            "topic_hits_finished": sum(bool(row["topic_hit"]) for row in finished),
            "style_mean_finished": mean([row["style"] for row in finished if row["style"] is not None]),
            "style_mean_all": mean([row["style"] for row in rows if row["style"] is not None]),
            "words_median_finished": sorted(row["words"] for row in finished)[len(finished) // 2] if finished else None,
            "repetition_mean": mean([row["repetition"] for row in rows]),
            "reasons": dict(Counter(row["reason"] for row in rows if not row["finished"])),
        })
    destination = EXP / "CHECKPOINT_TOURNAMENT_RESULTS.csv"
    fields = list(summary[0].keys()) if summary else ["stage"]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            flat = dict(row)
            flat["reasons"] = json.dumps(row["reasons"], ensure_ascii=False)
            writer.writerow(flat)
    print(json.dumps({"rows": len(scored), "groups": len(summary), "evaluator": EVALUATOR_VERSION}))
    for row in summary:
        if row["stage"] == "screen" and row["template"] == "direct":
            print(json.dumps(row))


if __name__ == "__main__":
    main()
