"""Dense retrieval and checkpoint 250 in one request. Eight new tokens."""
import json
from pathlib import Path

import unsloth  # noqa: F401  imported before transformers users below

import chromadb
from chromadb.config import Settings

from host_finetune.checkpoint250_pipeline import GenerationRequest, generate
from host_finetune.rag_runtime import resolve_rag
from host_finetune.rebuild_chroma import _embed_batch
from host_finetune.train_only_index import query_excerpts

selected = resolve_rag("v1")
client = chromadb.PersistentClient(path=str(selected["path"]), settings=Settings(anonymized_telemetry=False))
collection = client.get_collection(selected["collection"])
topic = "making the first sales hire"


def retriever(query: str, medium: str) -> dict:
    del medium
    vector = _embed_batch([query], "http://localhost:11434", "nomic-embed-text", cpu=True)[0]
    hits = query_excerpts(collection, vector, 2, where=None)
    return {"query": query, "hits": hits, "backend": "dense", "k": 2}


record = generate(
    GenerationRequest(topic=topic, dense=True, max_new_tokens=8, seed=250),
    retriever=retriever,
)
kept = {
    "backend": record["backend"],
    "retrieval": record["retrieval"],
    "adapter_sha256": record["adapter_sha256"],
    "prompt_tokens": record["prompt_tokens"],
    "excerpt_count": record["excerpt_count"],
    "validation_status": record["validation_status"],
    "stop_reason": record["stop_reason"],
    "answer": record["answer"],
    "instruction_has_excerpts": "Factual excerpts" in record["instruction"],
    "instruction_has_persona": "Structured persona profile" in record["instruction"],
}
out = Path(__file__).resolve().parents[1] / "raw" / "dense_together.json"
out.write_text(json.dumps(kept, indent=2), encoding="utf-8")
print(json.dumps(kept, indent=2))
