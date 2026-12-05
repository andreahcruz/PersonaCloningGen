"""Freeze train-only dense and LightRAG payloads. Does not generate or rebuild an index."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    DENSE_CANDIDATES,
    EMBED_MODEL,
    EVIDENCE_BUDGET,
    EXP,
    LIGHTRAG_COPY,
    LIGHTRAG_LLM,
    LIGHTRAG_MODE,
    LIGHTRAG_NUM_CTX,
    LIGHTRAG_SNAPSHOT,
    LIGHTRAG_TOP_K,
    OLLAMA,
    PILOT_IDS,
    load_topics,
    sha256_file,
)
from host_finetune.graph_relationships import relationship_prompt_block


def family_index(catalog_path: Path) -> list[dict]:
    rows = []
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
                "split": document.get("split"),
            })
    return rows


def blocked_groups(topic: dict, families: list[dict]) -> dict:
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
    return {"groups": sorted(groups), "duplicate_families": sorted(family_ids)}


def screen_hits(hits: list[dict], groups: set[str]) -> dict:
    kept = []
    excluded = []
    for hit in hits:
        group = str(hit.get("group_id") or "")
        split = str(hit.get("split") or "")
        if split and split != "train":
            excluded.append({"id": hit.get("id"), "reason": "non_train_split", "group_id": group})
            continue
        if not group:
            excluded.append({"id": hit.get("id"), "reason": "missing_group", "group_id": None})
            continue
        if group in groups:
            excluded.append({"id": hit.get("id"), "reason": "target_or_duplicate_family", "group_id": group})
            continue
        kept.append(hit)
        if len(kept) >= EVIDENCE_BUDGET:
            break
    return {"kept": kept, "excluded": excluded}


def dense_payloads(topics: dict[str, dict], groups_for: dict[str, set[str]]) -> tuple[dict, dict]:
    import chromadb
    from chromadb.config import Settings

    from host_finetune.rebuild_chroma import _embed_batch
    from host_finetune.train_only_index import assert_collection_allowed, query_excerpts

    assert_collection_allowed(CHROMA_COLLECTION)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(CHROMA_COLLECTION)
    count = collection.count()
    identity = {
        "status": "ready" if count == 21193 else "unexpected_count",
        "path": str(CHROMA_DIR),
        "collection": CHROMA_COLLECTION,
        "count": count,
        "embedding_model": EMBED_MODEL,
        "candidate_pool": DENSE_CANDIDATES,
        "kept_budget": EVIDENCE_BUDGET,
        "cpu_embed": True,
    }
    if count != 21193:
        return identity, {}
    payloads = {}
    for prompt_id, topic in topics.items():
        vectors = _embed_batch([topic["title"]], OLLAMA, EMBED_MODEL, cpu=True)
        hits = query_excerpts(collection, vectors[0], DENSE_CANDIDATES, where=None)
        screened = screen_hits(hits, groups_for[prompt_id])
        payloads[prompt_id] = {
            "query": topic["title"],
            "backend": "dense",
            "hits": screened["kept"],
            "excluded": screened["excluded"],
            "candidate_hits": len(hits),
        }
        print(f"dense {prompt_id} kept={len(screened['kept'])} excluded={len(screened['excluded'])}", flush=True)
    return identity, payloads


def filter_relationships(payload: dict, groups: set[str], families: list[dict]) -> str:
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


def lightrag_payloads(topics: dict[str, dict], groups_for: dict[str, set[str]], families: list[dict]) -> tuple[dict, dict]:
    from host_finetune.lightrag_backend import query_documents_sync, require_lightrag_package

    version = require_lightrag_package()
    if not LIGHTRAG_COPY.exists():
        shutil.copytree(LIGHTRAG_SNAPSHOT, LIGHTRAG_COPY)
    identity = {
        "status": "ready",
        "package_version": version,
        "snapshot": str(LIGHTRAG_SNAPSHOT),
        "query_copy": str(LIGHTRAG_COPY),
        "snapshot_untouched": True,
        "catalog_sha256": sha256_file(LIGHTRAG_SNAPSHOT / "catalog.jsonl"),
        "mode": LIGHTRAG_MODE,
        "top_k": LIGHTRAG_TOP_K,
        "num_ctx": LIGHTRAG_NUM_CTX,
        "evidence_budget": EVIDENCE_BUDGET,
        "llm": LIGHTRAG_LLM,
        "embed_model": EMBED_MODEL,
    }
    payloads = {}
    for prompt_id, topic in topics.items():
        try:
            payload = query_documents_sync(
                topic["title"],
                LIGHTRAG_COPY,
                LIGHTRAG_MODE,
                base_url=OLLAMA,
                extraction_model=LIGHTRAG_LLM,
                embed_model=EMBED_MODEL,
                evidence_budget=EVIDENCE_BUDGET,
                max_per_source=1,
                top_k=LIGHTRAG_TOP_K,
                num_ctx=LIGHTRAG_NUM_CTX,
            )
            screened = screen_hits(payload.get("hits") or [], groups_for[prompt_id])
            payloads[prompt_id] = {
                "query": topic["title"],
                "backend": "lightrag",
                "mode": LIGHTRAG_MODE,
                "status": payload.get("status"),
                "hits": screened["kept"],
                "excluded": screened["excluded"],
                "relationship_block": filter_relationships(payload, groups_for[prompt_id], families),
                "message": payload.get("message"),
            }
            print(
                f"lightrag {prompt_id} kept={len(screened['kept'])} "
                f"relationships={bool(payloads[prompt_id]['relationship_block'])}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            payloads[prompt_id] = {"backend": "lightrag", "status": "failed", "error": str(exc)[:800]}
            print(f"lightrag {prompt_id} failed {exc}", flush=True)
            identity["status"] = "partial"
    if payloads and all(item.get("status") == "failed" for item in payloads.values()):
        identity["status"] = "blocked"
    return identity, payloads


def main() -> None:
    topics = load_topics(PILOT_IDS)
    catalog = LIGHTRAG_SNAPSHOT / "catalog.jsonl"
    families = family_index(catalog) if catalog.is_file() else []
    family_fields = sorted({key for row in families[:1] for key in row})
    groups_for = {prompt_id: set(blocked_groups(topic, families)["groups"]) for prompt_id, topic in topics.items()}
    family_report = {prompt_id: blocked_groups(topic, families) for prompt_id, topic in topics.items()}
    dense_identity, dense = dense_payloads(topics, groups_for)
    try:
        lightrag_identity, lightrag = lightrag_payloads(topics, groups_for, families)
    except Exception as exc:  # noqa: BLE001
        lightrag_identity = {"status": "blocked", "error": str(exc)[:800]}
        lightrag = {}
        print(f"lightrag blocked {exc}", flush=True)
    out = EXP / "raw/retrieval.json"
    out.write_text(json.dumps({
        "family_fields_present": family_fields,
        "duplicate_family_values": sum(1 for row in families if row.get("duplicate_family")),
        "families": family_report,
        "dense_identity": dense_identity,
        "lightrag_identity": lightrag_identity,
        "dense": dense,
        "lightrag": lightrag,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"dense": dense_identity.get("status"), "lightrag": lightrag_identity.get("status")}, indent=2))


if __name__ == "__main__":
    main()
