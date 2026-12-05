"""Score the four-title Critique-Post-Edit screen with the October metrics."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import (  # noqa: E402
    PERSPECTIVE_FEATURE_NAMES,
    STYLE_FEATURE_NAMES,
    load_reference_texts,
    reference_profile,
    style_distance,
)

spec = importlib.util.spec_from_file_location(
    "score_suite",
    ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/config/score_suite.py",
)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def complete(text: str) -> float:
    return 1.0 if re.search(r"[.!?]\s*$", text or "") else 0.0


def main() -> None:
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    rows = [json.loads(line) for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {}
    for arm in ("checkpoint250", "hybrid", "ppo", "refresh"):
        subset = [row for row in rows if row["arm"] == arm]
        summary[arm] = {
            "style": round(sum(style_distance(row["output"], style) for row in subset) / len(subset), 3),
            "perspective": round(sum(style_distance(row["output"], perspective) for row in subset) / len(subset), 3),
            "topic": round(sum(suite.topic_coverage(row["title"], row["output"]) or 0 for row in subset) / len(subset), 3),
            "completion": round(sum(complete(row["output"]) for row in subset) / len(subset), 3),
            "repetition": round(sum(suite.repetition(row["output"]) for row in subset) / len(subset), 3),
            "words": round(sum(row["words"] for row in subset) / len(subset), 1),
            "numbers_not_in_title": round(sum(len(set(re.findall(r"\d+(?:\.\d+)?%?", row["output"])) - set(re.findall(r"\d+(?:\.\d+)?%?", row["title"]))) for row in subset) / len(subset), 2),
            "n": len(subset),
        }
        print(arm, summary[arm])
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
