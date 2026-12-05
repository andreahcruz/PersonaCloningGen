"""Score decoding generations and copy baseline rows from the tournament ledger."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import CHAR_LIMITS, EVALUATOR_VERSION, assess
from host_finetune.voice_distance import style_distance

PROFILES = json.loads(
    (ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8")
)
STYLE = {
    "blog": PROFILES["train_blog_excluding_panel"]["style"],
    "x": PROFILES["train_x"]["style"],
    "linkedin": PROFILES["train_linkedin"]["style"],
}


def topic_hit(text: str, groups: list[list[str]]) -> bool:
    folded = (text or "").casefold()
    return all(any(term.casefold() in folded for term in group) for group in groups)


def score(row: dict) -> dict:
    medium = row["medium"]
    answer = row.get("answer") or ""
    result = assess(medium, answer, stop_reason=row.get("stop_reason") or "other", hit_ceiling=bool(row.get("hit_ceiling")))
    distance = style_distance(answer, STYLE.get(medium))
    limit = CHAR_LIMITS.get(medium)
    return {
        "adapter": row.get("adapter") or row.get("name"),
        "setting": row.get("setting") or "baseline",
        "stage": row.get("stage") or "baseline_reuse",
        "key": row["key"],
        "medium": medium,
        "seed": row["seed"],
        "temperature": row.get("temperature"),
        "top_p": row.get("top_p"),
        "repetition_penalty": row.get("repetition_penalty"),
        "finished": result["finished"],
        "reason": result["reason"],
        "natural_eos": result["natural_eos"],
        "words": result["words"],
        "characters": result["characters"],
        "platform_ok": True if limit is None else result["characters"] <= limit,
        "style": None if distance is None else round(distance, 3),
        "topic_hit": topic_hit(answer, row.get("topic_groups") or []),
        "tokens": row.get("tokens"),
        "output_budget": row.get("output_budget"),
        "stop_reason": row.get("stop_reason"),
        "evaluator": EVALUATOR_VERSION,
    }


def main() -> None:
    panel = {row["key"]: row for row in json.loads((EXP / "DEVELOPMENT_EVALUATION_PANEL.json").read_text(encoding="utf-8"))["requests"]}
    wanted = {("pass2", key) for key in ["s-founder-x", "s-retention-x", "c-leadership-x", "c-enterprise-x", "c-leadership-blog", "c-leadership-linkedin"]}
    wanted |= {("dpo735", key) for key in ["s-founder-x", "s-retention-x", "c-leadership-x", "c-enterprise-x"]}
    rows = []
    for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("template") != "direct":
            continue
        if (row.get("name"), row.get("key")) not in wanted:
            continue
        if float(row.get("temperature")) != 0.7 or float(row.get("top_p")) != 0.9 or float(row.get("repetition_penalty")) != 1.15:
            continue
        row = dict(row)
        row["adapter"] = row["name"]
        row["setting"] = "baseline"
        row["stage"] = "baseline_reuse"
        row["topic_groups"] = panel[row["key"]].get("topic_groups") or []
        rows.append(score(row))
    path = EXP / "raw/decoding_generations.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(score(json.loads(line)))
    destination = EXP / "MEDIUM_DECODING_OPTIMIZATION_RESULTS.csv"
    fields = list(rows[0].keys()) if rows else ["adapter"]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "evaluator": EVALUATOR_VERSION}))
    for row in rows:
        print(json.dumps({k: row[k] for k in ("adapter", "setting", "key", "finished", "platform_ok", "topic_hit", "style", "characters", "reason")}))


if __name__ == "__main__":
    main()
