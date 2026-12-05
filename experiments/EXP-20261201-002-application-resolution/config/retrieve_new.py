"""Retrieve compact source material for the new development titles. Does not generate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EXP,
    LIGHTRAG_COPY,
    LIGHTRAG_SNAPSHOT,
    NEW_IDS,
    load_development,
)

OLLAMA = "http://localhost:11434"
EMBED = "nomic-embed-text"


def trim_words(text: str, limit: int) -> str:
    words = (text or "").split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]).rstrip(".,;:") + " ..."


def family_index(catalog_path: Path) -> list[dict]:
    rows = []
    if not catalog_path.is_file():
        return rows
    with catalog_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            document = json.loads(line)
            rows.append({
                "graph_document_id": document.get("graph_document_id"),
                "parent_graph_document_id": document.get("parent_graph_document_id"),
                "group_id": document.get("group_id"),
                "group_ids": document.get("group_ids") or [],
                "duplicate_family": document.get("duplicate_family") or document.get("family_id"),
                "near_duplicate_of": document.get("near_duplicate_of"),
            })
    return rows


def blocked_groups(topic: dict, families: list[dict]) -> set[str]:
    target = str(topic["group_id"])
    groups = {target}
    family_ids = set()
    for row in families:
        ids = {str(row["group_id"])} if row.get("group_id") else set()
        ids.update(str(item) for item in row.get("group_ids") or [] if item)
        if target in ids:
            if row.get("duplicate_family"):
                family_ids.add(str(row["duplicate_family"]))
            if row.get("near_duplicate_of"):
                groups.add(str(row["near_duplicate_of"]))
    if family_ids:
        for row in families:
            if str(row.get("duplicate_family") or "") in family_ids and row.get("group_id"):
                groups.add(str(row["group_id"]))
    return groups


def keep_hit(hit: dict, groups: set[str], medium: str | None) -> str:
    group = str(hit.get("group_id") or "")
    split = str(hit.get("split") or "")
    if split and split != "train":
        return "non_train_split"
    if not group:
        return "missing_group"
    if group in groups:
        return "target_or_duplicate_family"
    if medium and hit.get("medium") and hit.get("medium") != medium:
        return "wrong_medium"
    return ""


def filter_relationships(payload: dict, groups: set[str], families: list[dict]) -> str:
    from host_finetune.graph_relationships import relationship_prompt_block

    relationships = payload.get("relationships") or {}
    accepted = list(relationships.get("accepted") or [])
    by_parent = {}
    by_graph = {}
    for row in families:
        if row.get("parent_graph_document_id"):
            by_parent[str(row["parent_graph_document_id"])] = row
        if row.get("graph_document_id"):
            by_graph[str(row["graph_document_id"])] = row
    usable = []
    for record in accepted:
        owners = []
        for source_id in record.get("source_document_ids") or []:
            owners.append(by_parent.get(str(source_id)) or by_graph.get(str(source_id)))
        for graph_id in record.get("graph_document_ids") or []:
            owners.append(by_graph.get(str(graph_id)))
        owner_groups = set()
        for owner in owners:
            if not owner:
                continue
            if owner.get("group_id"):
                owner_groups.add(str(owner["group_id"]))
            owner_groups.update(str(item) for item in owner.get("group_ids") or [] if item)
        if not owner_groups or owner_groups & groups:
            continue
        if record.get("use_in_generation") and record.get("prompt_fact"):
            usable.append(record)
    return relationship_prompt_block(usable)


def dense(topics: dict, groups_for: dict) -> dict:
    import chromadb
    from chromadb.config import Settings

    from host_finetune.rebuild_chroma import _embed_batch
    from host_finetune.train_only_index import assert_collection_allowed, query_excerpts

    assert_collection_allowed(CHROMA_COLLECTION)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(CHROMA_COLLECTION)
    count = collection.count()
    if count != 21193:
        return {"status": "unexpected_count", "count": count, "topics": {}}
    payloads = {}
    for prompt_id, topic in topics.items():
        vector = _embed_batch([topic["title"]], OLLAMA, EMBED, cpu=True)[0]
        facts = []
        for hit in query_excerpts(collection, vector, 24, where=None):
            if keep_hit(hit, groups_for[prompt_id], None):
                continue
            facts.append({
                "id": hit.get("id"),
                "group_id": hit.get("group_id"),
                "medium": hit.get("medium"),
                "text": trim_words(hit.get("text") or "", 80),
            })
            if len(facts) >= 3:
                break
        style = {}
        for medium in ("blog", "x", "linkedin"):
            try:
                hits = query_excerpts(collection, vector, 16, where={"medium": medium})
            except Exception:
                hits = query_excerpts(collection, vector, 16, where=None)
            kept = []
            for hit in hits:
                if keep_hit(hit, groups_for[prompt_id], medium):
                    continue
                kept.append({"id": hit.get("id"), "group_id": hit.get("group_id"), "text": trim_words(hit.get("text") or "", 40)})
                if len(kept) >= 1:
                    break
            style[medium] = kept
        payloads[prompt_id] = {"factual": facts, "style": style}
        print(f"dense {prompt_id} facts={len(facts)}", flush=True)
    return {"status": "ready", "count": count, "topics": payloads}


def graph(topics: dict, groups_for: dict, families: list[dict]) -> dict:
    from host_finetune.lightrag_backend import query_documents_sync, require_lightrag_package

    version = require_lightrag_package()
    if not LIGHTRAG_COPY.exists():
        raise SystemExit("LightRAG query copy is missing; the snapshot was not copied")
    payloads = {}
    for prompt_id, topic in topics.items():
        try:
            payload = query_documents_sync(
                topic["title"], LIGHTRAG_COPY, "hybrid",
                base_url=OLLAMA, extraction_model="llama3.1:latest", embed_model=EMBED,
                evidence_budget=4, max_per_source=1, top_k=12, num_ctx=8192,
            )
            relationship = filter_relationships(payload, groups_for[prompt_id], families)
            lines = [line for line in relationship.splitlines() if line.strip()][:6]
            payloads[prompt_id] = {"status": payload.get("status"), "relationship_block": "\n".join(lines)}
            print(f"lightrag {prompt_id} lines={len(lines)}", flush=True)
        except Exception as exc:
            payloads[prompt_id] = {"status": "failed", "error": str(exc)[:500], "relationship_block": ""}
            print(f"lightrag {prompt_id} failed", flush=True)
    return {"status": "ready", "package_version": version, "topics": payloads}


def main() -> None:
    topics = load_development(NEW_IDS)
    families = family_index(LIGHTRAG_SNAPSHOT / "catalog.jsonl")
    groups_for = {prompt_id: blocked_groups(topic, families) for prompt_id, topic in topics.items()}
    out = {
        "groups": {key: sorted(value) for key, value in groups_for.items()},
        "dense": dense(topics, groups_for),
        "lightrag": graph(topics, groups_for, families),
    }
    destination = EXP / "raw/retrieval_new.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"dense": out["dense"].get("status"), "lightrag": out["lightrag"].get("status")}))


if __name__ == "__main__":
    main()
