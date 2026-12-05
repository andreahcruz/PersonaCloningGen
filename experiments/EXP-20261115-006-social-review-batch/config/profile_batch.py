"""Summarize the finished review batch. Does not call the label model."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_review_batch as batch

OUT = batch.OUT
DESIGN_A = batch.ROOT / "experiments/EXP-20261115-001-complete-document-sft/config/execution_dataset.jsonl"


def percentile(values: list[int], p: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def dist(values: list[int]) -> dict:
    return {
        "n": len(values),
        "min": min(values) if values else 0,
        "p25": percentile(values, 0.25),
        "median": percentile(values, 0.50),
        "p75": percentile(values, 0.75),
        "max": max(values) if values else 0,
        "mean": round(sum(values) / len(values), 1) if values else 0,
        "sum": sum(values),
    }


def main() -> None:
    rows = [json.loads(line) for line in (OUT / "review_candidates.jsonl").open(encoding="utf-8") if line.strip()]
    admitted = [json.loads(line) for line in batch.ADMITTED.open(encoding="utf-8") if line.strip()]
    held = batch.blocked_groups(admitted)
    norms = [batch.norm_body(row["body"]) for row in rows]
    near = []
    for i, left in enumerate(norms):
        for right in norms[i + 1:]:
            if left == right or batch.jaccard(left, right) >= 0.8:
                near.append(i)
                break
    risk_terms = {
        "event_or_signup": ("webinar", "register", "join us", "saastr annual", "vip summit"),
        "hiring": ("we're hiring", "now hiring", "job opening", "join our team"),
        "link_pointer": ("my answer to", "http://", "https://"),
    }
    risks = {}
    for name, terms in risk_terms.items():
        hits = []
        for row in rows:
            body = row["body"].lower()
            if any(term in body for term in terms):
                hits.append(row["review_id"])
        risks[name] = {"count": len(hits), "review_ids": hits}

    by_platform = {}
    for platform in ("linkedin", "x"):
        subset = [row for row in rows if row["platform"] == platform]
        by_platform[platform] = {
            "count": len(subset),
            "origin": dict(Counter(row["origin"] for row in subset)),
            "content_class": dict(Counter(row["content_class"] for row in subset)),
            "words": dist([row["words"] for row in subset]),
            "supervised_tokens": dist([row["supervised_tokens"] for row in subset]),
            "topic_words": dist([row["topic_words"] for row in subset]),
            "short_posts_under_20_words": sum(row["words"] < 20 for row in subset),
        }
    design = []
    with DESIGN_A.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                design.append(json.loads(line))
    design_train = design[:-16]
    design_tokens = Counter()
    design_docs = Counter()
    for row in design_train:
        design_tokens[row["source"]] += row["supervised_tokens"]
        design_docs[row["source"]] += 1

    profile = {
        "rows": len(rows),
        "sha256": hashlib.sha256((OUT / "review_candidates.jsonl").read_bytes()).hexdigest(),
        "platforms": by_platform,
        "origins": dict(Counter(row["origin"] for row in rows)),
        "splits": dict(Counter(row["split"] for row in rows)),
        "verifier_decisions": dict(Counter(row["verifier_decision"] for row in rows)),
        "unique_source_ids": len({row["source_document_id"] for row in rows}),
        "unique_groups": len({row["group_id"] for row in rows}),
        "duplicate_source_ids": len(rows) - len({row["source_document_id"] for row in rows}),
        "duplicate_groups": len(rows) - len({row["group_id"] for row in rows}),
        "held_family_overlap": sum(row["group_id"] in held for row in rows),
        "non_train": sum(row["split"] != "train" for row in rows),
        "near_duplicates": len(near),
        "human_fields_preset": sum(
            row["topic_suitable"] is not None
            or row["final_human_verification"] is not None
            or row["human_decision"] is not None
            for row in rows
        ),
        "style_suitable_true": sum(bool(row["style_suitable"]) for row in rows),
        "risk_flags": risks,
        "supervised_tokens": sum(row["supervised_tokens"] for row in rows),
        "design_a_train_documents": dict(design_docs),
        "design_a_train_tokens": dict(design_tokens),
        "design_a_train_rows": len(design_train),
    }
    (OUT / "metrics" / "review_batch_profile.json").write_text(
        json.dumps(profile, indent=2), encoding="utf-8"
    )
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
