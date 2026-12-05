"""Count admitted-train social posts by content class. Does not call a model."""
from __future__ import annotations

import collections
import json
from pathlib import Path

from classify_content import classify

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    counts = collections.Counter()
    token_sums = collections.Counter()
    reason_counts = collections.Counter()
    out_path = OUT / "raw" / "train_social_classes.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for row in read_jsonl(ADMITTED):
            if row["split"] != "train" or row["source"] not in {"x", "linkedin"}:
                continue
            result = classify(row["body"], row)
            n += 1
            key = (row["source"], result["content_class"])
            counts[key] += 1
            token_sums[key] += int(row["supervised_tokens"])
            reason_counts[(row["source"], result["reject_reason"] or "eligible")] += 1
            handle.write(json.dumps({
                "id": row["id"],
                "source": row["source"],
                "split": row["split"],
                "group_id": row["group_id"],
                "words": len(row["body"].split()),
                "supervised_tokens": row["supervised_tokens"],
                "authorship": row.get("authorship"),
                **result,
            }, ensure_ascii=False) + "\n")
    summary = {
        "admitted_train_social": n,
        "by_source_class": {f"{source}:{content_class}": count for (source, content_class), count in sorted(counts.items())},
        "supervised_tokens_by_source_class": {
            f"{source}:{content_class}": token_sums[(source, content_class)]
            for source, content_class in sorted(counts)
        },
        "reasons": {f"{source}:{reason}": count for (source, reason), count in sorted(reason_counts.items())},
    }
    (OUT / "metrics" / "class_counts.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["by_source_class"], indent=2))


if __name__ == "__main__":
    main()
