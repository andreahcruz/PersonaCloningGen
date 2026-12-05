"""Score TinyStyler outputs with the unchanged October distance functions."""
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
    frozen = json.loads((EXP / "metrics" / "frozen_inputs.json").read_text(encoding="utf-8"))
    originals = [{"arm": "original", "input_id": row["id"], "source": row["text"], "output": row["text"]} for row in frozen["inputs"]]
    scored = []
    for row in originals + rows:
        text = row["output"]
        scored.append({
            "arm": row["arm"],
            "input_id": row["input_id"],
            "words": len(text.split()),
            "full_style": style_distance(text, style),
            "perspective": style_distance(text, perspective),
        })
    (EXP / "metrics" / "october_scores.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8",
    )
    arms = sorted({row["arm"] for row in scored})
    for arm in arms:
        subset = [row for row in scored if row["arm"] == arm]
        style_mean = sum(row["full_style"] for row in subset) / len(subset)
        perspective_mean = sum(row["perspective"] for row in subset) / len(subset)
        words = sum(row["words"] for row in subset) / len(subset)
        print(f"{arm} style {style_mean:.3f} perspective {perspective_mean:.3f} words {words:.1f}")


if __name__ == "__main__":
    main()
