"""Mechanical scores for saved independent drafts. Does not assign topic codes."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
import sys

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


def repetition_ratio(text: str) -> float:
    words = [word.casefold() for word in (text or "").split()]
    if len(words) < 12:
        return 0.0
    windows = [" ".join(words[index:index + 4]) for index in range(len(words) - 3)]
    counts = Counter(windows)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return round(repeated / len(windows), 4)


def main() -> None:
    source = EXP / "raw/generations.jsonl"
    rows = []
    if source.is_file():
        with source.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                answer = row.get("answer") or ""
                scored = assess(row["medium"], answer, stop_reason=row.get("stop_reason") or "other", hit_ceiling=bool(row.get("hit_ceiling")))
                limit = CHAR_LIMITS.get(row["medium"])
                distance = style_distance(answer, STYLE[row["medium"]])
                rows.append({
                    "experiment_id": "EXP-20261203-001-independent-architecture-eval",
                    "model_id": row.get("adapter"),
                    "model_hash": row.get("model_hash"),
                    "architecture_id": row.get("arm"),
                    "panel": "independent-20261203",
                    "split": "reserved",
                    "medium": row.get("medium"),
                    "request_id": row.get("key"),
                    "seed": row.get("seed"),
                    "evaluator": EVALUATOR_VERSION,
                    "finished": scored["finished"],
                    "reason": scored["reason"],
                    "natural_eos": scored["natural_eos"],
                    "platform_ok": True if limit is None else scored["characters"] <= limit,
                    "characters": scored["characters"],
                    "words": scored["words"],
                    "tokens": row.get("tokens"),
                    "style_distance": None if distance is None else round(distance, 4),
                    "repetition": repetition_ratio(answer),
                    "stop_reason": row.get("stop_reason"),
                    "seconds": row.get("seconds"),
                    "prompt_tokens": row.get("prompt_tokens"),
                    "output_budget": row.get("output_budget"),
                    "topic_code": "",
                    "coherence": "",
                    "perspective": "",
                    "topic_status": "pending agent-assisted or human reading",
                    "raw_output": "raw/generations.jsonl",
                })
    destination = EXP / "INDEPENDENT_EVALUATION_RESULTS.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "evaluator": EVALUATOR_VERSION}))


if __name__ == "__main__":
    main()
