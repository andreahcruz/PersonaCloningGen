"""Score the frozen panel. Does not generate."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import style_distance

suite_spec = importlib.util.spec_from_file_location(
    "score_suite_sft", ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(suite_spec)
suite_spec.loader.exec_module(suite)
profiles = json.loads((ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8"))
KEY = {"blog": "train_blog_excluding_panel", "x": "train_x", "linkedin": "train_linkedin"}


def hits(text: str, needles: list[str]) -> int:
    folded = text.casefold().replace(",", "")
    return sum(1 for needle in needles if needle.casefold().replace(",", "") in folded)


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "raw/generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for row in rows:
        answer = row["answer"]
        bundle = profiles[KEY[row["medium"]]]
        scored.append({
            "adapter": row["adapter"],
            "key": row["key"],
            "medium": row["medium"],
            "chars": len(answer),
            "tokens": row["generated_tokens"],
            "hit_ceiling": row["hit_ceiling"],
            "style": round(style_distance(answer, bundle["style"]), 3),
            "topic_coverage": round(suite.topic_coverage(row["title"], answer), 3),
            "required_hits": hits(answer, row.get("required") or []),
            "required_total": len(row.get("required") or []),
            "answer": answer,
        })
    (EXP / "metrics/scored.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    comparison = ROOT / "research_campaign/CHECKPOINT_COMPARISON.csv"
    with comparison.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key for key in scored[0] if key != "answer"])
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items() if key != "answer"} for row in scored)
    print(json.dumps([{key: value for key, value in row.items() if key != "answer"} for row in scored], indent=2))


if __name__ == "__main__":
    main()
