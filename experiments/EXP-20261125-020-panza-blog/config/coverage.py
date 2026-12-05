"""Count local Lemkin blog URLs already assigned to a split or index."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
HELD = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"


def main() -> None:
    urls = []
    with CLEAN.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                urls.append(json.loads(line).get("url"))
    assigned = {}
    for line in SEQUENCES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("source") == "blog":
            assigned[row["source_line"]] = row["split"]
    reserved = set()
    for path in (TOPICS, HELD):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if str(row.get("id", "")).startswith("blog:"):
                    reserved.add(int(str(row["id"]).split(":", 1)[1]))
    unused_lines = [index for index in range(1, len(urls) + 1) if index not in assigned and index not in reserved]
    print(json.dumps({
        "local_blogs": len(urls),
        "unique_urls": len(set(urls)),
        "assigned_lines": len(assigned),
        "splits": {name: sum(1 for value in assigned.values() if value == name) for name in sorted(set(assigned.values()))},
        "reserved_topic_or_test_ids": len(reserved),
        "lines_absent_from_sequences_and_reserved_ids": len(unused_lines),
        "duplicate_url_count": len(urls) - len(set(urls)),
    }, indent=2))


if __name__ == "__main__":
    main()
