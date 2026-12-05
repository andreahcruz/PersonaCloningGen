"""See whether reviewed social posts are the same texts as the joint rows."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PRIOR = ROOT / "experiments/EXP-20261201-006-targeted-joint/raw/joint.jsonl"
CANDIDATES = ROOT / "experiments/EXP-20261115-006-social-review-batch/review_candidates.jsonl"
OUTCOMES = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/raw/batch_outcomes.jsonl"


def norm(text: str) -> str:
    return " ".join((text or "").split())


def main() -> None:
    joint: dict[str, list[str]] = {}
    for line in PRIOR.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "persona" and row.get("medium") in {"x", "linkedin"}:
            joint.setdefault(norm(row["output"]), []).append(str(row["source_document_id"]))
    counts = Counter()
    for line in CANDIDATES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        label = "match" if norm(row.get("body")) in joint else "miss"
        counts[f"{row.get('platform')}:{label}"] += 1
    outcomes = Counter()
    for line in OUTCOMES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        outcomes[f"{row.get('platform')}:{row.get('final_decision')}"] += 1
    print(json.dumps({"joint_unique_texts": len(joint), "candidate_match": dict(counts), "outcomes": dict(outcomes)}, indent=2))


if __name__ == "__main__":
    main()
