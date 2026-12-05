"""Score the application-resolution drafts. Does not generate."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CAMPAIGN, EXP, PREV, PREV_RUNS, read_jsonl
from host_finetune.voice_distance import style_distance

ROOT = Path(__file__).resolve().parents[3]
ending_spec = importlib.util.spec_from_file_location(
    "ending_diag", ROOT / "experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py",
)
ending = importlib.util.module_from_spec(ending_spec)
ending_spec.loader.exec_module(ending)
suite_spec = importlib.util.spec_from_file_location(
    "score_suite_app", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(suite_spec)
suite_spec.loader.exec_module(suite)

PROFILE_KEY = {"blog": "train_blog_excluding_panel", "x": "train_x", "linkedin": "train_linkedin"}


def mean(values: list[float]) -> float | None:
    values = [value for value in values if isinstance(value, (int, float))]
    return round(sum(values) / len(values), 3) if values else None


def hits(text: str, needles: list[str] | None) -> list[str]:
    folded = (text or "").casefold().replace(",", "")
    found = []
    for needle in needles or []:
        if needle.casefold().replace(",", "") in folded:
            found.append(needle)
    return found


def score_row(row: dict, profiles: dict) -> dict:
    answer = row.get("answer") or ""
    medium = row.get("medium")
    bundle = profiles[PROFILE_KEY[medium]]
    label = ending.classify(answer)
    required = row.get("required") or []
    distractors = row.get("distractors") or []
    got = hits(answer, required)
    bad = hits(answer, distractors)
    return {
        "phase": row.get("phase"),
        "key": row.get("key"),
        "medium": medium,
        "prompt_id": row.get("prompt_id"),
        "condition": row.get("condition"),
        "words": len(answer.split()),
        "chars": len(answer),
        "prompt_tokens": row.get("prompt_tokens"),
        "generated_tokens": row.get("generated_tokens"),
        "stop_reason": row.get("stop_reason"),
        "seconds": row.get("seconds"),
        "ceiling": row.get("ceiling"),
        "dropped_blocks": "|".join(row.get("dropped_blocks") or []),
        "style_medium": round(style_distance(answer, bundle["style"]), 3),
        "topic_coverage": round(suite.topic_coverage(row.get("title") or "", answer), 3),
        "repetition": suite.repetition(answer),
        "ending_class": label,
        "high_confidence_incomplete": label in ending.HIGH_CONFIDENCE,
        "required_hits": len(got),
        "required_total": len(required),
        "distractor_hits": len(bad),
        "says_missing": "missing" in answer.casefold(),
        "reused_from": row.get("reused_from"),
        "analysis_status": "invalid_prompt_bug" if row.get("phase") == "confirm" and row.get("condition") in {"minimal", "length"} else "valid",
    }


def main() -> None:
    profiles = json.loads((PREV / "metrics/reference_profiles.json").read_text(encoding="utf-8"))
    rows = [row for row in read_jsonl(EXP / "raw/runs.jsonl") if row.get("answer")]
    scored = [score_row(row, profiles) for row in rows]
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    destination = CAMPAIGN / "TARGETED_ARCHITECTURE_COMPARISON.csv"
    fields = list(scored[0].keys()) if scored else ["key"]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(scored)
    summary = {}
    for row in scored:
        bucket = summary.setdefault(row["phase"], {}).setdefault(row["medium"], {}).setdefault(row["condition"], [])
        bucket.append(row)
    compact = {}
    for phase, mediums in summary.items():
        compact[phase] = {}
        for medium, conditions in mediums.items():
            compact[phase][medium] = {}
            for condition, items in conditions.items():
                compact[phase][medium][condition] = {
                    "n": len(items),
                    "style": mean([item["style_medium"] for item in items]),
                    "topic": mean([item["topic_coverage"] for item in items]),
                    "chars": mean([item["chars"] for item in items]),
                    "tokens": mean([item["generated_tokens"] for item in items]),
                    "eos": sum(item["stop_reason"] == "eos" for item in items),
                    "incomplete": sum(bool(item["high_confidence_incomplete"]) for item in items),
                    "required_full": sum(item["required_total"] and item["required_hits"] == item["required_total"] for item in items),
                    "distractor": sum(item["distractor_hits"] > 0 for item in items),
                    "says_missing": sum(bool(item["says_missing"]) for item in items),
                }
    (EXP / "metrics/summary.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")
    print(json.dumps({"scored": len(scored), "phases": list(compact)}))


if __name__ == "__main__":
    main()
