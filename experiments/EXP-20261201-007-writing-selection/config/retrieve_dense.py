"""One dense query for founder-led sales. Does not rebuild the index or generate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parents[1]
CHROMA_DIR = ROOT / "host_finetune/output/chroma_lemkin_train_only"
COLLECTION = "lemkin_train_only"
QUERY = "founder-led sales"


def trim(text: str, limit: int) -> str:
    words = (text or "").split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]).rstrip(".,;:") + " ..."


def main() -> None:
    import chromadb
    from chromadb.config import Settings

    from host_finetune.rebuild_chroma import _embed_batch
    from host_finetune.train_only_index import assert_collection_allowed, query_excerpts

    assert_collection_allowed(COLLECTION)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(COLLECTION)
    count = collection.count()
    vector = _embed_batch([QUERY], "http://localhost:11434", "nomic-embed-text", cpu=True)[0]
    facts = []
    for hit in query_excerpts(collection, vector, 24, where=None):
        if str(hit.get("split") or "train") not in {"", "train"}:
            continue
        if not hit.get("group_id") or not hit.get("text"):
            continue
        facts.append({
            "id": hit.get("id"),
            "medium": hit.get("medium"),
            "group_id": hit.get("group_id"),
            "distance": hit.get("distance"),
            "text": trim(hit.get("text") or "", 80),
        })
        if len(facts) >= 3:
            break
    style = {}
    for medium, limit in (("blog", 90), ("x", 40), ("linkedin", 70)):
        kept = []
        try:
            hits = query_excerpts(collection, vector, 24, where={"medium": medium})
        except Exception:
            hits = []
        for hit in hits:
            if not hit.get("text"):
                continue
            kept.append({
                "id": hit.get("id"),
                "group_id": hit.get("group_id"),
                "distance": hit.get("distance"),
                "text": trim(hit.get("text") or "", limit),
            })
            if len(kept) >= 2:
                break
        style[medium] = kept
    report = {
        "query": QUERY,
        "collection": COLLECTION,
        "count": count,
        "embedding_model": "nomic-embed-text",
        "cpu_embed": True,
        "factual": facts,
        "style": {medium: len(rows) for medium, rows in style.items()},
        "note": "These passages are retrieved evidence for a later architecture arm. They are not target-derived.",
    }
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/dense.json").write_text(json.dumps({"report": report, "style": style}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()