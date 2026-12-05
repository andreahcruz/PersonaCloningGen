"""Find short train-owned excerpts for the verified-context diagnostic."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/raw/lightrag_query_copy/catalog.jsonl"
FROZEN = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"


def frozen_groups() -> set[str]:
    found = set()
    with FROZEN.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
                found.add(str(row["group_id"]))
    return found


def main() -> None:
    blocked = frozen_groups()
    hits = []
    with CATALOG.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            text = row.get("text") or ""
            folded = text.casefold()
            if not any(term in folded for term in ("renew", "first vp", "founder-led", "logo churn")):
                continue
            if str(row.get("group_id") or "") in blocked or row.get("split") != "train":
                continue
            words = text.split()
            if not (12 <= len(words) <= 80):
                continue
            hits.append({
                "id": row.get("graph_document_id"),
                "medium": row.get("medium"),
                "words": len(words),
                "source": row.get("source_file"),
                "preview": " ".join(words[:40]),
            })
    print(json.dumps(hits[:40], indent=2, ensure_ascii=False))
    print("count", len(hits))


if __name__ == "__main__":
    main()
