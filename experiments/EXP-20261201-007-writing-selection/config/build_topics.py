"""Build topic-conditioned social rows from audited labels. Does not train."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261201-006-targeted-joint"
SOCIAL = ROOT / "experiments/EXP-20261115-007-automated-topic-repair/raw/batch_outcomes.jsonl"
CANDIDATES = ROOT / "experiments/EXP-20261115-006-social-review-batch/review_candidates.jsonl"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import keep_topic, words  # noqa: E402


def norm(text: str) -> str:
    return " ".join((text or "").split())


def main() -> None:
    by_id = {}
    by_text = {}
    for line in (PRIOR / "raw/joint.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "persona" and row.get("medium") in {"x", "linkedin"}:
            by_id[str(row.get("source_document_id"))] = row
            by_text.setdefault(norm(row["output"]), row)
    bodies = {}
    for line in CANDIDATES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            bodies[str(row.get("source_document_id"))] = row.get("body") or ""
    kept = []
    seen = set()
    rejected = Counter()
    for line in SOCIAL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("final_decision") != "AUTO_ACCEPT" or not row.get("final_topic"):
            rejected["not_auto_accept"] += 1
            continue
        platform = row.get("platform")
        source_id = str(row.get("source_document_id"))
        post = by_id.get(source_id)
        matched_by = "source_id"
        if post is None or post["medium"] != platform:
            post = by_text.get(norm(bodies.get(source_id, "")))
            matched_by = "normalized_text"
        if post is None or post["medium"] != platform:
            rejected["not_in_joint_persona"] += 1
            continue
        topic = " ".join(str(row["final_topic"]).split())
        if not 2 <= len(words(topic)) <= 16:
            rejected["topic_length"] += 1
            continue
        ok, label = keep_topic(topic, post["output"], platform)
        if not ok:
            rejected[label] += 1
            continue
        key = (platform, post["source_document_id"])
        if key in seen:
            rejected["duplicate_post"] += 1
            continue
        seen.add(key)
        name = "X" if platform == "x" else "LinkedIn"
        article = "an" if platform == "x" else "a"
        kept.append({
            "id": f"topic2-{post['source_document_id']}",
            "medium": platform,
            "topic": topic,
            "overlap_class": label,
            "instruction": f"Write {article} {name} post in the style of Jason Lemkin about: {topic}",
            "output": post["output"],
            "group_id": post.get("group_id"),
            "source_document_id": post.get("source_document_id"),
            "label_source_document_id": source_id,
            "matched_by": matched_by,
            "persona_row_id": post.get("id"),
            "repair_count": row.get("repair_count"),
            "human_approved": bool(row.get("human_approved")),
            "provenance": "EXP-20261115-007 AUTO_ACCEPT final_topic; not human-approved; ordinary topical overlap allowed",
        })
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept)
    destination = EXP / "raw/social_topics.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(payload, encoding="utf-8")
    counts = Counter(row["medium"] for row in kept)
    report = {
        "rows": len(kept),
        "by_medium": dict(counts),
        "matched_by": dict(Counter(row["matched_by"] for row in kept)),
        "rejected": dict(rejected),
        "repeated_topic_strings": [
            {"topic": topic, "count": count}
            for topic, count in Counter(row["topic"].casefold() for row in kept).most_common(12)
            if count > 1
        ],
    }
    (EXP / "metrics/social_topics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
