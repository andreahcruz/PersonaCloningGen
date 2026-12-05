"""Summarize saved automatic retrieval and check candidate source eligibility. Does not print frozen titles."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261202-003-model-tournament"
CATALOG = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/raw/lightrag_query_copy/catalog.jsonl"
FROZEN = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
WANTED = {
    "gd_13748852582b62cb8d40e795",
    "gd_35814a36a9b1f3b837986159",
    "gd_2c957f14a38fcd59365f4dce",
    "gd_1533cc903c2153ac92a1a879",
    "gd_04053f899537a50f399f23eb",
    "gd_0011ae744ca49f3de80ffa70",
    "gd_4a43f417f05adae4a6a25373",
}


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
    catalog = {}
    with CATALOG.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("graph_document_id") in WANTED:
                catalog[row["graph_document_id"]] = row
    cards = []
    for graph_id, row in catalog.items():
        group = str(row.get("group_id") or "")
        cards.append({
            "id": graph_id,
            "medium": row.get("medium"),
            "split": row.get("split"),
            "source_file": row.get("source_file"),
            "words": len((row.get("text") or "").split()),
            "frozen_group": group in blocked,
            "group_id": group,
            "preview": " ".join((row.get("text") or "").split()[:70]),
        })
    samples = []
    seen = set()
    path = PRIOR / "raw/architecture_generations.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("arm") not in {"D", "E", "F"}:
                continue
            if row.get("subject") not in {
                "how long a founder should keep selling before hiring a VP of Sales",
                "keeping customers after the first renewal",
            }:
                continue
            marker = (row.get("subject"), row.get("arm"))
            if marker in seen:
                continue
            seen.add(marker)
            retrieved = row.get("retrieved") or {}
            samples.append({
                "subject": row.get("subject"),
                "arm": row.get("arm"),
                "dense_id": row.get("dense_id"),
                "personarag_id": row.get("personarag_id"),
                "lightrag_id": row.get("lightrag_id"),
                "dense_preview": " ".join(((retrieved.get("dense") or "").split())[:80]),
                "persona_preview": " ".join(((retrieved.get("personarag") or "").split())[:80]),
                "graph_preview": " ".join(((retrieved.get("lightrag") or "").split())[:80]),
            })
    context = json.loads((PRIOR / "metrics/architecture_context.json").read_text(encoding="utf-8"))
    queries = {
        key: value.get("rewritten_query")
        for key, value in (context.get("subjects") or {}).items()
        if "founder" in key or "retention" in key or "renewal" in key or "VP" in key
    }
    (EXP / "metrics/retrieval_samples.json").write_text(json.dumps({
        "frozen_development_groups": len(blocked),
        "candidates": cards,
        "automatic": samples,
        "rewritten_queries": queries,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"candidates": len(cards), "automatic": len(samples), "frozen_groups": len(blocked)}))


if __name__ == "__main__":
    main()
