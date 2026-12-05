"""Freeze one retrieval bundle per architecture-subset request. Does not generate."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

from chromadb import PersistentClient
from chromadb.config import Settings

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.train_only_index import ollama_embed_body, query_excerpts
from persona_pipeline.jobs.persona_rag import persona_alignment_score, rewrite_query

CATALOG = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/raw/lightrag_query_copy/catalog.jsonl"
PROFILE = json.loads(
    (ROOT / "experiments/EXP-20261202-003-model-tournament/config/persona_profile_mapped.json").read_text(encoding="utf-8")
)
FROZEN = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"


def embed(text: str) -> list[float]:
    payload = ollama_embed_body([text], "nomic-embed-text", cpu=True)
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/embed",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode())
    return body["embeddings"][0]


def blocked_groups(sample_families: set[str]) -> set[str]:
    found = set(sample_families)
    with FROZEN.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stage") in {"development", "confirmation"} and row.get("group_id"):
                found.add(str(row["group_id"]))
    return found


def usable(hits: list[dict], blocked: set[str]) -> dict | None:
    pool = []
    for hit in hits:
        if str(hit.get("group_id") or "") in blocked:
            continue
        if str(hit.get("split") or "train") not in {"", "train"}:
            continue
        text = hit.get("text") or ""
        if len(text.split()) < 40:
            continue
        pool.append(hit)
    if not pool:
        return None
    hit = pool[0]
    return {
        "id": hit.get("id"),
        "group_id": hit.get("group_id"),
        "medium": hit.get("medium"),
        "text": " ".join((hit.get("text") or "").split()[:90]),
        "origin": "lemkin_train_only",
    }


def lightrag_note(query: str, blocked: set[str]) -> dict | None:
    needle = query.casefold()
    with CATALOG.open(encoding="utf-8") as handle:
        for line in handle:
            if needle not in line.casefold():
                continue
            row = json.loads(line)
            if str(row.get("group_id") or "") in blocked:
                continue
            words = (row.get("text") or "").split()
            if len(words) < 40:
                continue
            return {
                "id": row.get("graph_document_id"),
                "text": " ".join(words[:90]),
                "origin": "lightrag_query_copy",
                "return_type": "stored catalog passage, not a live graph proposition",
            }
    return None


def main() -> None:
    sample = json.loads((EXP / "INDEPENDENT_SAMPLE_MANIFEST.json").read_text(encoding="utf-8"))
    requests = [row for row in sample["requests"] if row.get("architecture_subset")]
    families = {str(row["family_id"]) for row in sample["requests"]}
    blocked = blocked_groups(families)
    client = PersistentClient(
        path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection("lemkin_train_only")
    words = PROFILE.get("style", {}).get("characteristic_words", [])
    bundles = {}
    for index, item in enumerate(requests, start=1):
        query = item.get("topic") or item.get("title") or item["prompt"]
        plain = query_excerpts(collection, embed(query), 8)
        rewritten = rewrite_query(query, PROFILE)
        ranked_hits = query_excerpts(collection, embed(rewritten), 8)
        ranked = sorted(ranked_hits, key=lambda hit: persona_alignment_score(hit.get("text") or "", words), reverse=True)
        dense = usable(plain, blocked)
        persona = usable(ranked, blocked)
        bundles[item["key"]] = {
            "query": query,
            "rewritten_query": rewritten,
            "dense": dense,
            "personarag": persona,
            "lightrag": lightrag_note(query, blocked),
            "same_dense_and_persona_text": (dense or {}).get("text") == (persona or {}).get("text"),
        }
        print(f"frozen {index}/{len(requests)} {item['key']}", flush=True)
    destination = EXP / "metrics/frozen_context.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({
        "collection": "lemkin_train_only",
        "embedding_model": "nomic-embed-text",
        "profile": "experiments/EXP-20261202-003-model-tournament/config/persona_profile_mapped.json",
        "profile_sha256": PROFILE.get("source_sha256"),
        "lightrag": "query-copy catalog substring, not a live ontology",
        "requests": bundles,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"frozen": len(bundles)}))


if __name__ == "__main__":
    main()
