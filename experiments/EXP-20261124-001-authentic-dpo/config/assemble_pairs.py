"""Assemble two preference strategies and record length and topic differences."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SUITE_PATH = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py"
spec = importlib.util.spec_from_file_location("blog_score_suite", SUITE_PATH)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    selected = {row["id"]: row for row in read_jsonl(EXP / "raw" / "selected.jsonl")}
    rejected = read_jsonl(EXP / "raw" / "rejected.jsonl")
    kept = {name: [] for name in ("base", "checkpoint250")}
    dropped = []
    for row in rejected:
        chosen = selected[row["id"]]
        text = (row.get("rejected") or "").strip()
        words = len(text.split())
        coverage = suite.topic_coverage(row["title"], text)
        reason = None
        if words < 40:
            reason = "short_or_empty"
        elif coverage is not None and coverage < 0.15:
            reason = "off_topic"
        elif text == chosen["chosen"]:
            reason = "duplicate_of_chosen"
        if reason:
            dropped.append({"id": row["id"], "source": row["source"], "reason": reason, "words": words, "topic_coverage": coverage})
            continue
        kept[row["source"]].append({
            "id": row["id"],
            "title": row["title"],
            "prompt": row["instruction"],
            "chosen": chosen["chosen"],
            "rejected": text,
            "chosen_words": chosen["chosen_words"],
            "rejected_words": words,
            "word_ratio": round(words / chosen["chosen_words"], 3),
            "rejected_topic_coverage": coverage,
            "rejection_source": row["source"],
            "note": "Authentic article is the chosen writing example. It is not a factual-quality judgment.",
        })
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    for name, rows in kept.items():
        path = EXP / "raw" / f"pairs_{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "strategies": {name: len(rows) for name, rows in kept.items()},
        "dropped": dropped,
        "length": {
            name: {
                "mean_chosen_words": round(sum(row["chosen_words"] for row in rows) / len(rows), 1),
                "mean_rejected_words": round(sum(row["rejected_words"] for row in rows) / len(rows), 1),
                "mean_word_ratio": round(sum(row["word_ratio"] for row in rows) / len(rows), 3),
            }
            for name, rows in kept.items() if rows
        },
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "pair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
