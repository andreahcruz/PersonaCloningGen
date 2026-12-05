"""Cache blog dense evidence and one style exemplar.

Retrieval is the EXP-004 C06 implementation. Validation and test families,
gold titles, the independent prompts, and the protected-reserve URL slugs are
exclusion keys. Their URL list is not copied into this experiment.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXP,
    PRIOR,
    ROOT,
    benchmark_requests,
    northwind_requests,
    record_runtime,
)


def load_prepare():
    saved = sys.modules.pop("common", None)
    sys.path.insert(0, str(PRIOR / "config"))
    spec = importlib.util.spec_from_file_location(
        "hybrid_c06_prepare",
        PRIOR / "config/prepare.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        if saved is not None:
            sys.modules["common"] = saved
    return module


def blocked_sets(prepare) -> tuple[list[dict], set[str], set[str], dict]:
    rows, blocked_groups, blocked_ids = prepare.load_admitted()
    extra_ids, extra_titles = prepare.exclusion_norms()
    blocked_ids.update(extra_ids)
    matched = 0
    for row in rows:
        title = prepare.norm(row.get("title") or "")
        url_slug = prepare.slug(row.get("url") or "")
        if title in extra_titles or url_slug in extra_titles:
            blocked_ids.add(row["id"])
            if row.get("group_id"):
                blocked_groups.add(row["group_id"])
            matched += 1
    for item in benchmark_requests():
        if item.get("family_id"):
            blocked_groups.add(item["family_id"])
    summary = {
        "admitted_rows": len(rows),
        "blocked_ids": len(blocked_ids),
        "blocked_groups": len(blocked_groups),
        "admitted_rows_matching_evaluation_titles_or_slugs": matched,
        "exclusion_title_count": len(extra_titles),
        "note": "Protected-reserve URLs were used only as exclusion slugs and were not written here.",
    }
    return rows, blocked_groups, blocked_ids, summary


def cache_one(prepare, collection, embed_query, item: dict, rows: list[dict], blocked_groups: set[str], blocked_ids: set[str]) -> dict:
    query = {
        "id": item["key"],
        "group_id": item.get("family_id"),
        "medium": "blog",
        "request": item["prompt"],
    }
    body = item["prompt"]
    pool = [row for row in rows if row["split"] == "train"]
    started = time.perf_counter()
    dense = prepare.dense_hits(collection, embed_query, query, body, blocked_groups, blocked_ids)
    dense_seconds = time.perf_counter() - started
    started = time.perf_counter()
    style = prepare.style_hit(query, pool, body, blocked_groups, blocked_ids)
    style_seconds = time.perf_counter() - started
    return {
        "dense": dense,
        "style": style,
        "retrieval_seconds": round(dense_seconds, 3),
        "style_seconds": round(style_seconds, 3),
        "evidence_truncated": bool((dense.get("budget") or {}).get("truncated")),
        "evidence_words": (dense.get("budget") or {}).get("words"),
    }


def main() -> None:
    prepare = load_prepare()
    import chromadb
    from chromadb.config import Settings
    from host_finetune.canonical_embeddings import embed_query

    started = time.perf_counter()
    rows, blocked_groups, blocked_ids, summary = blocked_sets(prepare)
    benchmark = benchmark_requests()
    planted = northwind_requests()
    blogs = [item for item in benchmark + planted if item["medium"] == "blog"]
    collection = chromadb.PersistentClient(
        path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"),
        settings=Settings(anonymized_telemetry=False),
    ).get_collection("lemkin_train_only")
    summary["chroma_collection"] = "lemkin_train_only"
    summary["chroma_count"] = collection.count()
    summary["embedding_model"] = "nomic-embed-text"
    cache = {"summary": summary, "prompts": {}}
    missing_style = []
    for index, item in enumerate(blogs, start=1):
        slot = cache_one(prepare, collection, embed_query, item, rows, blocked_groups, blocked_ids)
        cache["prompts"][item["key"]] = slot
        if not slot.get("style"):
            missing_style.append(item["key"])
        if index % 6 == 0 or index == len(blogs):
            print(json.dumps({"cached": index, "of": len(blogs), "key": item["key"]}), flush=True)
    path = EXP / "raw/context_cache.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP / "raw/benchmark_prompts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in benchmark),
        encoding="utf-8",
    )
    (EXP / "raw/northwind_prompts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in planted),
        encoding="utf-8",
    )
    (EXP / "metrics/retrieval_exclusions.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    record_runtime("dense_and_style", time.perf_counter() - started, prompts=len(blogs))
    if missing_style:
        raise SystemExit(f"style exemplar missing for {missing_style}")
    empty = [key for key, slot in cache["prompts"].items() if not (slot.get("dense") or {}).get("hits")]
    print(json.dumps({"blogs": len(blogs), "empty_dense": empty, "exclusion": summary}), flush=True)


if __name__ == "__main__":
    main()
