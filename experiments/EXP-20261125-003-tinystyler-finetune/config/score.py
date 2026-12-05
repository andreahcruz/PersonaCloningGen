"""Score the short rewrites with the unchanged October distance functions."""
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
    frozen = json.loads((ROOT / "experiments/EXP-20261123-004-tinystyler-pretrained/metrics/frozen_inputs.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    originals = [{"arm": "original", "input_id": row["id"], "output": row["text"], "missing_digits": [], "new_digits": []} for row in frozen["inputs"]]
    scored = []
    for row in originals + rows:
        scored.append({
            "arm": row["arm"], "input_id": row["input_id"], "words": len(row["output"].split()),
            "full_style": style_distance(row["output"], style),
            "perspective": style_distance(row["output"], perspective),
            "missing_digits": len(row.get("missing_digits", [])),
            "new_digits": len(row.get("new_digits", [])),
        })
    (EXP / "metrics" / "scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")
    for arm in ("original", "pretrained", "similarity", "author"):
        subset = [row for row in scored if row["arm"] == arm]
        print(arm, {
            "style": round(sum(row["full_style"] for row in subset) / len(subset), 3),
            "perspective": round(sum(row["perspective"] for row in subset) / len(subset), 3),
            "words": round(sum(row["words"] for row in subset) / len(subset), 1),
        })


if __name__ == "__main__":
    main()
