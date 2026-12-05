"""Development check for the content classifier. Not the fresh validation sample."""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from classify_content import classify

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
EXPECTED = {
    "x:12422": "short_observation",
    "x:15487": "short_observation",
    "x:11143": "short_observation",
    "x:2709": "short_observation",
    "x:19162": "short_observation",
    "x:11035": "short_observation",
    "x:23360": "link_pointer",
    "x:24123": "link_pointer",
    "x:11499": "ambiguous",
    "x:23769": "link_pointer",
    "linkedin:1587": "event_schedule",
    "linkedin:44": "promotion",
    "linkedin:1761": "original_argument",
    "linkedin:151": "job_ad",
    "linkedin:338": "promotion",
    "x:1731": "event_schedule",
    "x:241": "promotion",
    "linkedin:829": "event_schedule",
    "linkedin:1369": "event_schedule",
    "linkedin:1075": "original_argument",
    "linkedin:320": "personal_anecdote",
    "x:3516": "promotion",
}


def main() -> None:
    rows = []
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == "train" and row["source"] in {"x", "linkedin"}:
                rows.append(row)
    mismatches = []
    counts = collections.Counter()
    by_class = collections.defaultdict(list)
    for row in rows:
        result = classify(row["body"], row)
        counts[(row["source"], result["content_class"], result["style_eligible"], result["topic_eligible"])] += 1
        by_class[(row["source"], result["content_class"])].append(row)
        if row["id"] in EXPECTED and result["content_class"] != EXPECTED[row["id"]]:
            mismatches.append((row["id"], EXPECTED[row["id"]], result["content_class"], result["reject_reason"]))
    spot_ids = []
    rng = random.Random(17)
    spot_path = OUT / "raw" / "dev_spotcheck.jsonl"
    spot_path.parent.mkdir(parents=True, exist_ok=True)
    with spot_path.open("w", encoding="utf-8") as handle:
        for key in sorted(by_class):
            pool = by_class[key][:]
            rng.shuffle(pool)
            for row in pool[:2]:
                result = classify(row["body"], row)
                spot_ids.append(row["id"])
                handle.write(json.dumps({
                    "id": row["id"],
                    "source": row["source"],
                    "words": len(row["body"].split()),
                    **result,
                    "body": row["body"][:500],
                }, ensure_ascii=False) + "\n")
    print("mismatches", len(mismatches))
    for item in mismatches:
        print(item)
    print("counts")
    for key, count in sorted(counts.items()):
        print(key, count)
    print("spot", len(spot_ids))


if __name__ == "__main__":
    main()
