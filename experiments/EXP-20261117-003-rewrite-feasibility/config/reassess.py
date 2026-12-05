"""Score the saved 150 pairs with the corrected checker. Does not edit them."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OLD = EXP.parents[0] / "EXP-20261117-002-contrastive-style" / "CONTRASTIVE_PAIR_CANDIDATES.jsonl"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_v2 import assess


def main() -> None:
    rows = [json.loads(line) for line in OLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for row in rows:
        result = assess(row["authentic_text"], row["rewrite_text"])
        scored.append({
            "pair_id": row["pair_id"],
            "medium": row["medium"],
            "partition": row["partition"],
            "old_label": row["label"],
            "new_label": result["label"],
            "hard": result["hard"],
            "warnings": result["warnings"],
            "word_ratio": result["word_ratio"],
            "shared_run": result["shared_run"],
            "introduced_connectives": result["introduced_connectives"],
        })
    out = EXP / "metrics/reassessed.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")
    summary = {
        "old": dict(Counter(row["old_label"] for row in scored)),
        "new": dict(Counter(row["new_label"] for row in scored)),
        "by_medium": {
            medium: dict(Counter(row["new_label"] for row in scored if row["medium"] == medium))
            for medium in ("blog", "linkedin", "x")
        },
        "hard_reasons": dict(Counter(reason for row in scored for reason in row["hard"])),
        "warning_reasons": dict(Counter(reason for row in scored for reason in row["warnings"])),
        "old_suitable_now": dict(Counter(row["new_label"] for row in scored if row["old_label"] == "SUITABLE_CANDIDATE")),
        "content_ok": sum(row["new_label"] == "CONTENT_OK" for row in scored),
    }
    (EXP / "metrics/reassess_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
