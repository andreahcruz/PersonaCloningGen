"""Score the short style-transfer outputs. Do not compare them with full articles."""
from __future__ import annotations

import json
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


def main() -> None:
    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    rows = [json.loads(line) for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {}
    for arm in ("base", "twain", "austen", "uniform", "learned", "lemkin_direct"):
        subset = [row for row in rows if row["arm"] == arm]
        summary[arm] = {
            "style": round(sum(style_distance(row["output"], style) for row in subset) / len(subset), 3),
            "perspective": round(sum(style_distance(row["output"], perspective) for row in subset) / len(subset), 3),
            "words": round(sum(len(row["output"].split()) for row in subset) / len(subset), 1),
            "n": len(subset),
        }
        print(arm, summary[arm])
    (EXP / "metrics" / "scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
