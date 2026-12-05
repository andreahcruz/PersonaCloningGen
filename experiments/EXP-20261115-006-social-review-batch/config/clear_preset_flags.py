"""Leave human flags unset. Classifier eligibility stays on its own fields."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
ADMITTED = Path(__file__).resolve().parents[3] / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
HELD_OUT_BLOGS = {"blog:2126", "blog:2998"}


def main() -> None:
    rows = [json.loads(line) for line in (OUT / "review_candidates.jsonl").open(encoding="utf-8") if line.strip()]
    for row in rows:
        row["style_suitable"] = None
        row["topic_suitable"] = None
        row["final_human_verification"] = None
        row["rejection_reason"] = None
        row["human_decision"] = None
        row["human_explanation"] = None
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (OUT / "review_candidates.jsonl").write_text(text, encoding="utf-8")
    (OUT / "review_candidates.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    blog_groups = set()
    for line in ADMITTED.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("source") == "blog" and row.get("split") == "train" and row["id"] not in HELD_OUT_BLOGS:
            blog_groups.add(row["group_id"])
    overlap = sorted({row["group_id"] for row in rows} & blog_groups)
    print("sha", hashlib.sha256(text.encode("utf-8")).hexdigest())
    print("blog_group_overlap", len(overlap))


if __name__ == "__main__":
    main()
