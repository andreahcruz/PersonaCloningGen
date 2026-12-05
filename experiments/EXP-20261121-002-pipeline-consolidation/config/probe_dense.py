"""One train-only dense query. Does not generate."""
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings

from host_finetune.rag_runtime import resolve_rag
from host_finetune.rebuild_chroma import _embed_batch
from host_finetune.train_only_index import query_excerpts

selected = resolve_rag("v1")
client = chromadb.PersistentClient(path=str(selected["path"]), settings=Settings(anonymized_telemetry=False))
collection = client.get_collection(selected["collection"])
topic = "making the first sales hire"
vector = _embed_batch([topic], "http://localhost:11434", "nomic-embed-text", cpu=True)[0]
hits = query_excerpts(collection, vector, 3, where=None)
report = {
    "collection": selected["collection"],
    "documents": collection.count(),
    "query": topic,
    "hits": len(hits),
    "hit_ids": [hit.get("id") for hit in hits],
    "generated": False,
}
out = Path(__file__).resolve().parents[1] / "metrics" / "dense_probe.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report))
