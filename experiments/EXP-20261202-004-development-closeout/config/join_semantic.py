"""Join blinded semantic labels to model identity and completion. Writes the joint table."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
RELEVANT = {"direct", "partial"}
STRICT = {"direct"}


def main() -> None:
    key = {row["code"]: row for row in json.loads((EXP / "config/social_key.json").read_text(encoding="utf-8"))}
    labels = json.loads((EXP / "metrics/semantic_labels.json").read_text(encoding="utf-8"))["labels"]
    missing = sorted(set(key) ^ set(labels))
    if missing:
        raise SystemExit(f"label mismatch: {missing}")
    rows = []
    for code, meta in key.items():
        label = labels[code]
        relevance = label["relevance"]
        finished = bool(meta["finished"])
        platform = bool(meta["platform_ok"])
        rows.append({
            "code": code,
            "name": meta["name"],
            "stage": meta["stage"],
            "key": meta["key"],
            "medium": meta["medium"],
            "topic_family": meta["topic_family"],
            "frequency": meta["frequency"],
            "finished": finished,
            "platform_ok": platform,
            "lexical_topic_hit": meta["lexical_topic_hit"],
            "relevance": relevance,
            "topic_relevant_inclusive": relevance in RELEVANT,
            "topic_relevant_strict": relevance in STRICT,
            "joint_inclusive": finished and platform and relevance in RELEVANT,
            "joint_strict": finished and platform and relevance in STRICT,
            "substance": label["substance"],
            "promo": label["promo"],
            "style_plausible": label["style_plausible"],
            "note": label["note"],
            "style_distance": meta["style"],
            "words": meta["words"],
            "characters": meta["characters"],
            "completion_reason": meta["reason"],
        })
    rows.sort(key=lambda row: (row["name"], row["stage"], row["medium"], row["key"]))
    destination = EXP / "SOCIAL_JOINT_SUCCESS_METRICS.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["name"], row["stage"], row["medium"])].append(row)
    summary = []
    for group, items in sorted(groups.items()):
        n = len(items)
        summary.append({
            "name": group[0], "stage": group[1], "medium": group[2], "n": n,
            "finished": sum(row["finished"] for row in items),
            "platform_ok": sum(row["platform_ok"] for row in items),
            "lexical_hits": sum(row["lexical_topic_hit"] for row in items),
            "direct": sum(row["relevance"] == "direct" for row in items),
            "partial": sum(row["relevance"] == "partial" for row in items),
            "neighboring": sum(row["relevance"] == "neighboring" for row in items),
            "unrelated": sum(row["relevance"] == "unrelated" for row in items),
            "ambiguous": sum(row["relevance"] == "ambiguous" for row in items),
            "joint_inclusive": sum(row["joint_inclusive"] for row in items),
            "joint_strict": sum(row["joint_strict"] for row in items),
            "promo": sum(row["promo"] for row in items),
        })
    print(json.dumps(summary, indent=2))
    print("relevance", dict(Counter(row["relevance"] for row in rows)))
    crossed = sum(1 for row in rows if row["lexical_topic_hit"] != row["topic_relevant_inclusive"])
    print(json.dumps({"lexical_versus_inclusive_disagreements": crossed, "n": len(rows)}))


if __name__ == "__main__":
    main()
