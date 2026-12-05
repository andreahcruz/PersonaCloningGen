"""Provenance check, then one bounded LightRAG context query.

The 3-document default store is refused. This does not generate with the adapter
and does not turn LightRAG on for the demonstration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from host_finetune.checkpoint250_pipeline import EXPANDED_LIGHTRAG  # noqa: E402
from host_finetune.lightrag_backend import query_documents_sync  # noqa: E402

DEFAULT = ROOT / "artifacts" / "lightrag" / "model_f" / "storage"
OUT = Path(__file__).resolve().parents[1] / "raw" / "lightrag_query.json"
QUERY = "What should a founder check before making the first sales hire?"


def catalog_stats(path: Path) -> dict:
    catalog = path / "catalog.jsonl"
    if not catalog.is_file():
        return {"path": str(path), "catalog_exists": False, "rows": 0, "bytes": 0}
    text = catalog.read_text(encoding="utf-8")
    return {
        "path": str(path),
        "catalog_exists": True,
        "rows": sum(1 for line in text.splitlines() if line.strip()),
        "bytes": catalog.stat().st_size,
    }


def main() -> None:
    default = catalog_stats(DEFAULT)
    expanded = catalog_stats(EXPANDED_LIGHTRAG)
    summary_path = EXPANDED_LIGHTRAG / "reports" / "indexing_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    if default["rows"] >= 100:
        raise SystemExit("The default store no longer looks like the 3-document catalog. Stop and re-read it.")
    if expanded["rows"] < 1000:
        raise SystemExit(f"Expanded catalog has {expanded['rows']} rows. A live query was not run.")
    completed = int(summary.get("completed_graph_indexed") or 0)
    eligible = int(summary.get("eligible_documents") or 0)
    if completed < 1000 or eligible < completed:
        raise SystemExit("Expanded indexing summary does not describe a usable partial graph.")
    payload = query_documents_sync(
        QUERY,
        EXPANDED_LIGHTRAG,
        "hybrid",
        base_url="http://localhost:11434",
        evidence_budget=2,
        max_per_source=1,
    )
    hits = []
    for hit in payload.get("hits") or []:
        text = hit.get("text") or ""
        hits.append({
            "source_id": hit.get("source_id") or hit.get("doc_id") or hit.get("id"),
            "characters": len(text),
            "text": text,
        })
    record = {
        "query": QUERY,
        "mode": "hybrid",
        "only_need_context": True,
        "default_store": default,
        "expanded_store": expanded,
        "completed_graph_indexed": completed,
        "eligible_documents": eligible,
        "pending_documents": summary.get("pending_documents"),
        "permanent_failures": summary.get("permanent_failures"),
        "partial_index": completed < eligible,
        "status": payload.get("status"),
        "message": payload.get("message"),
        "hit_count": len(hits),
        "hits": hits,
        "relationship_count": len(payload.get("relationships") or []),
        "quality_improvement_claimed": False,
        "enabled_by_default": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: record[key] for key in ("status", "hit_count", "partial_index", "completed_graph_indexed")}, indent=2))


if __name__ == "__main__":
    main()
