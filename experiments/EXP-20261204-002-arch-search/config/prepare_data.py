"""Build the 96-configuration training files and the round-1 eval prompts.

Retrieval is cached once per post. The same posts are used inside a
specialization. Joint training uses a subset of those posts so the total
example count matches a specialized run.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261203-002-medium-alignment/config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS, _FORMAT  # noqa: E402
from render_context import render  # noqa: E402
from prepare_proxy_sft import content_words, profile_text, supports  # noqa: E402

ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
SEED = 29805
TRAIN_N = 64
EVAL_N = 50
ROUND1_N = 5
SEQ_CAP = 2048
ALREADY_USED = {
    "blog:2138", "blog:3283", "blog:2802",
    "linkedin:14", "linkedin:53", "linkedin:150",
    "x:15", "x:33", "x:16",
}
BANDS = {
    "blog": (200, 1200),
    "linkedin": (40, 500),
    "x": (8, 90),
}


def configs() -> list[dict]:
    rows = []
    for spec in ("blog", "linkedin", "x", "joint"):
        for retrieval in ("none", "dense", "lightrag"):
            for profile in (0, 1):
                for style in (0, 1):
                    for formatting in (0, 1):
                        rows.append({
                            "id": f"{spec}__{retrieval}__p{profile}s{style}f{formatting}",
                            "specialization": spec,
                            "retrieval": retrieval,
                            "profile": bool(profile),
                            "style": bool(style),
                            "format": bool(formatting),
                        })
    return rows


def request_for(row: dict) -> str:
    title = (row.get("title") or "").strip()
    body = row.get("body") or ""
    if row["medium"] == "blog" and title:
        return f"Write a blog post about: {title}"
    words = [word for word in re.findall(r"[A-Za-z0-9']+", body) if len(word) > 3][:8]
    label = "an X post" if row["medium"] == "x" else "a LinkedIn post"
    return f"Write {label} about: {' '.join(words)}"


def load_rows() -> tuple[list[dict], set[str]]:
    blocked = set()
    rows = []
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") in {"validation", "test"} and row.get("group_id"):
                blocked.add(row["group_id"])
            if row.get("source") not in {"blog", "linkedin", "x"}:
                continue
            body = (row.get("body") or "").strip()
            if not body:
                continue
            rows.append({
                "id": row.get("id"),
                "group_id": row.get("group_id"),
                "medium": row.get("source"),
                "split": row.get("split"),
                "title": row.get("title") or "",
                "body": body,
            })
    return rows, blocked


def select(rows: list[dict], tokenizer) -> dict:
    rng = random.Random(SEED)
    chosen = {}
    notes = {}
    for medium, (low, high) in BANDS.items():
        pool = [row for row in rows if row["split"] == "train" and row["medium"] == medium]
        rng.shuffle(pool)
        kept = []
        relaxed = high
        for row in pool:
            tokens = len(tokenizer(row["body"], add_special_tokens=False)["input_ids"])
            if low <= tokens <= relaxed:
                row = dict(row)
                row["body_tokens"] = tokens
                row["request"] = request_for(row)
                kept.append(row)
            if len(kept) == TRAIN_N:
                break
        if len(kept) < TRAIN_N:
            relaxed = high * 2
            have = {row["id"] for row in kept}
            for row in pool:
                if row["id"] in have:
                    continue
                tokens = len(tokenizer(row["body"], add_special_tokens=False)["input_ids"])
                if low <= tokens <= relaxed:
                    row = dict(row)
                    row["body_tokens"] = tokens
                    row["request"] = request_for(row)
                    kept.append(row)
                if len(kept) == TRAIN_N:
                    break
        notes[medium] = {"selected": len(kept), "token_high": relaxed}
        chosen[medium] = kept
    eval_rows = {}
    for medium in BANDS:
        pool = [
            row for row in rows
            if row["split"] == "validation" and row["medium"] == medium and row["id"] not in ALREADY_USED
        ]
        rng.shuffle(pool)
        picked = []
        for row in pool[:EVAL_N]:
            row = dict(row)
            row["request"] = request_for(row)
            row["source_words"] = len(row["body"].split())
            picked.append(row)
        picked.sort(key=lambda row: row["source_words"])
        # Spread the first panel across short, mid, long, and a numeric post.
        indexes = [1, len(picked) // 4, len(picked) // 2, 3 * len(picked) // 4, len(picked) - 2]
        panel = [picked[index] for index in indexes]
        used = {row["id"] for row in panel}
        rest = [row for row in picked if row["id"] not in used]
        eval_rows[medium] = panel + rest
    return {"train": chosen, "eval": eval_rows, "selection_notes": notes}


def style_for(row: dict, pool: list[dict], blocked: set[str]) -> dict | None:
    target = content_words(row["body"])
    best = None
    best_score = -1
    for candidate in pool:
        if candidate["group_id"] == row.get("group_id") or candidate["group_id"] in blocked:
            continue
        if candidate["id"] == row["id"]:
            continue
        score = len(target & content_words(candidate["body"]))
        if score > best_score:
            best = candidate
            best_score = score
    if best is None:
        return None
    return {"source_id": best["id"], "text": " ".join(best["body"].split()[:70])}


def dense_for(collection, embed_query, row: dict, blocked: set[str]) -> list[dict]:
    from host_finetune.train_only_index import query_excerpts

    vector = embed_query(row["request"], cpu=True)
    where = {"$and": [{"split": "train"}, {"medium": row["medium"]}]}
    try:
        hits = query_excerpts(collection, vector, 8, where=where)
    except Exception:
        hits = query_excerpts(collection, vector, 8, where={"split": "train"})
    kept = []
    for hit in hits:
        if hit.get("group_id") in blocked or hit.get("group_id") == row.get("group_id"):
            continue
        text = " ".join((hit.get("text") or "").split()[:120])
        if not text or not supports(row["body"], text):
            continue
        kept.append({"source_id": hit.get("id") or hit.get("group_id"), "text": text})
        if len(kept) == 2:
            break
    return kept


def lightrag_session(jobs: list[dict], blocked: set[str], cache: dict) -> None:
    import asyncio

    from host_finetune.checkpoint250_pipeline import EXPANDED_LIGHTRAG
    from host_finetune.graph_relationships import validate_relationships
    from host_finetune.lightrag_backend import (
        DEFAULT_EMBED_MODEL,
        DEFAULT_EXTRACTION_MODEL,
        build_lightrag,
        normalize_lightrag_data,
        read_catalog,
        read_failed_document_ids,
        require_lightrag_mode,
        require_ollama_models,
    )

    async def run() -> None:
        from lightrag import QueryParam

        mode = require_lightrag_mode("hybrid")
        base_url = "http://127.0.0.1:11434"
        require_ollama_models(base_url, DEFAULT_EXTRACTION_MODEL, DEFAULT_EMBED_MODEL)
        catalog = read_catalog(EXPANDED_LIGHTRAG / "catalog.jsonl")
        rag = build_lightrag(
            EXPANDED_LIGHTRAG,
            base_url,
            DEFAULT_EXTRACTION_MODEL,
            DEFAULT_EMBED_MODEL,
            num_ctx=4096,
        )
        await rag.initialize_storages()
        try:
            for index, job in enumerate(jobs, start=1):
                if job["key"] in cache:
                    continue
                started = time.perf_counter()
                try:
                    payload = await rag.aquery_data(
                        job["query"],
                        param=QueryParam(
                            mode=mode,
                            only_need_context=True,
                            top_k=12,
                            chunk_top_k=6,
                            enable_rerank=False,
                        ),
                    )
                    failed_ids = read_failed_document_ids(EXPANDED_LIGHTRAG)
                    normalized = normalize_lightrag_data(
                        payload,
                        catalog,
                        mode=mode,
                        evidence_budget=2,
                        max_per_source=1,
                        failed_document_ids=failed_ids,
                    )
                    relationships = validate_relationships(
                        normalized.get("relationship_candidates") or [],
                        catalog,
                        failed_document_ids=failed_ids,
                    )
                    lines = []
                    for hit in normalized.get("hits") or []:
                        if hit.get("group_id") in job["blocked"]:
                            continue
                        text = " ".join((hit.get("text") or "").split()[:80])
                        if text:
                            lines.append({"source_id": hit.get("id") or hit.get("source_id"), "text": text})
                    for item in (relationships.get("accepted") or [])[:2]:
                        text = item.get("prompt_fact") or item.get("support_span") or ""
                        text = " ".join(text.split()[:40])
                        if text:
                            lines.append({"source_id": item.get("source_id"), "text": text})
                    cache[job["key"]] = lines[:4]
                    cache[job["key"] + "|unsupported"] = not any(
                        supports(job["target"], line["text"]) for line in cache[job["key"]]
                    )
                except Exception as exc:
                    cache[job["key"]] = []
                    cache[job["key"] + "|error"] = str(exc)[:300]
                if index % 5 == 0:
                    save_cache(cache)
                    print(f"lightrag {index}/{len(jobs)} last {time.perf_counter() - started:.1f}s", flush=True)
        finally:
            await rag.finalize_storages()

    asyncio.run(run())


def save_cache(cache: dict) -> None:
    path = EXP / "raw/retrieval_cache.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache), encoding="utf-8")


def render_row(row: dict, config: dict, profile: str, evidence: list[dict], graph: list[dict], style: dict | None) -> list[dict]:
    contract = {"medium": row["medium"]}
    if row["medium"] in PLATFORM_CHAR_LIMITS:
        contract["character_limit"] = PLATFORM_CHAR_LIMITS[row["medium"]]
    payload = {
        "schema": "generator-context.v1",
        "request": row["request"],
        "medium_contract": contract,
        "persona_guidance": profile if config["profile"] else "",
        "style_examples": [style] if config["style"] and style else [],
        "factual_evidence": evidence if config["retrieval"] == "dense" else [],
        "graph_propositions": graph if config["retrieval"] == "lightrag" else [],
    }
    messages = render(payload)
    if config["format"] and messages and messages[0]["role"] == "system":
        messages[0] = dict(messages[0])
        messages[0]["content"] = messages[0]["content"] + "\n\nFormat instructions\n" + _FORMAT[row["medium"]]
    return messages


def encode(tokenizer, messages: list[dict], target: str | None) -> dict | None:
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)
    prompt_ids = prompt["input_ids"]
    if prompt_ids and isinstance(prompt_ids[0], list):
        prompt_ids = prompt_ids[0]
    if target is None:
        return {"input_ids": prompt_ids, "prompt_len": len(prompt_ids)}
    full_messages = list(messages) + [{"role": "assistant", "content": target}]
    full = tokenizer.apply_chat_template(full_messages, tokenize=True, add_generation_prompt=False, return_dict=True)
    full_ids = full["input_ids"]
    if full_ids and isinstance(full_ids[0], list):
        full_ids = full_ids[0]
    if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) > SEQ_CAP:
        return None
    return {"input_ids": full_ids, "prompt_len": len(prompt_ids)}


def main() -> None:
    import chromadb
    from chromadb.config import Settings
    from transformers import AutoTokenizer
    from host_finetune.canonical_embeddings import embed_query

    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct", local_files_only=True)
    rows, blocked = load_rows()
    selected = select(rows, tokenizer)
    profile = profile_text()
    matrix = configs()
    (EXP / "config").mkdir(parents=True, exist_ok=True)
    (EXP / "config/matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    train_groups = {row["group_id"] for medium in selected["train"].values() for row in medium}
    del train_groups
    style_pool = [row for medium in selected["train"].values() for row in medium]
    cache_path = EXP / "raw/retrieval_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    collection = chromadb.PersistentClient(
        path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"),
        settings=Settings(anonymized_telemetry=False),
    ).get_collection("lemkin_train_only")
    jobs = []
    for medium, posts in selected["train"].items():
        for row in posts:
            key = f"dense|{row['id']}"
            if key not in cache:
                cache[key] = dense_for(collection, embed_query, row, blocked)
            style_key = f"style|{row['id']}"
            if style_key not in cache:
                cache[style_key] = style_for(row, style_pool, blocked)
            jobs.append({
                "key": f"lightrag|{row['id']}",
                "query": row["request"],
                "target": row["body"],
                "blocked": blocked | {row["group_id"]},
            })
    for medium, posts in selected["eval"].items():
        for row in posts[:ROUND1_N]:
            key = f"dense|{row['id']}"
            if key not in cache:
                cache[key] = dense_for(collection, embed_query, row, blocked | {row["group_id"]})
            style_key = f"style|{row['id']}"
            if style_key not in cache:
                cache[style_key] = style_for(row, style_pool, blocked | {row["group_id"]})
            jobs.append({
                "key": f"lightrag|{row['id']}",
                "query": row["request"],
                "target": row["body"],
                "blocked": blocked | {row["group_id"]},
            })
    save_cache(cache)
    print(f"dense cached, lightrag jobs {len(jobs)}", flush=True)
    lightrag_session(jobs, blocked, cache)
    save_cache(cache)
    manifest_posts = {
        "seed": SEED,
        "train_counts": {medium: len(rows) for medium, rows in selected["train"].items()},
        "joint_exposure": {"blog": 22, "linkedin": 22, "x": 20, "total": 64},
        "specialized_exposure": 64,
        "eval_round1": {medium: [row["id"] for row in rows[:ROUND1_N]] for medium, rows in selected["eval"].items()},
        "selection_notes": selected["selection_notes"],
        "lightrag_num_ctx": 4096,
        "note": "LightRAG query context is 4096 rather than the 32768 production default so keyword extraction does not occupy the GPU for the whole night. The graph and evidence budget are unchanged.",
    }
    (EXP / "raw/posts_manifest.json").write_text(json.dumps(manifest_posts, indent=2), encoding="utf-8")
    slim = {
        "train": {
            medium: [{key: row[key] for key in ("id", "group_id", "medium", "request", "body", "body_tokens")} for row in posts]
            for medium, posts in selected["train"].items()
        },
        "eval": {
            medium: [{key: row[key] for key in ("id", "group_id", "medium", "request", "body", "source_words")} for row in posts]
            for medium, posts in selected["eval"].items()
        },
    }
    (EXP / "raw/selected_posts.json").write_text(json.dumps(slim), encoding="utf-8")
    train_dir = EXP / "raw/train"
    eval_dir = EXP / "raw/eval_round1"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    dropped = {}
    for config in matrix:
        spec = config["specialization"]
        if spec == "joint":
            ordered = []
            pools = [selected["train"][medium] for medium in ("blog", "linkedin", "x")]
            counts = [22, 22, 20]
            for pool, count in zip(pools, counts):
                ordered.extend(pool[:count])
            # Round-robin so a 32-step window is not one medium.
            mixed = []
            buckets = {"blog": [], "linkedin": [], "x": []}
            for row in ordered:
                buckets[row["medium"]].append(row)
            while any(buckets.values()):
                for medium in ("x", "linkedin", "blog"):
                    if buckets[medium]:
                        mixed.append(buckets[medium].pop(0))
            posts = mixed
        else:
            posts = selected["train"][spec]
        encoded_rows = []
        for row in posts:
            evidence = cache.get(f"dense|{row['id']}") or []
            graph = cache.get(f"lightrag|{row['id']}") or []
            style = cache.get(f"style|{row['id']}")
            messages = render_row(row, config, profile, evidence, graph, style)
            encoded = encode(tokenizer, messages, row["body"])
            if encoded is None:
                dropped[config["id"]] = dropped.get(config["id"], 0) + 1
                continue
            encoded_rows.append({
                "id": row["id"],
                "medium": row["medium"],
                "input_ids": encoded["input_ids"],
                "prompt_len": encoded["prompt_len"],
            })
        (train_dir / f"{config['id']}.json").write_text(json.dumps(encoded_rows), encoding="utf-8")
        eval_posts = selected["eval"][spec][:ROUND1_N] if spec != "joint" else []
        if spec == "joint":
            eval_posts = [row for medium in ("blog", "linkedin", "x") for row in selected["eval"][medium][:ROUND1_N]]
        eval_rows = []
        for row in eval_posts:
            evidence = cache.get(f"dense|{row['id']}") or []
            graph = cache.get(f"lightrag|{row['id']}") or []
            style = cache.get(f"style|{row['id']}")
            messages = render_row(row, config, profile, evidence, graph, style)
            encoded = encode(tokenizer, messages, None)
            eval_rows.append({
                "id": row["id"],
                "medium": row["medium"],
                "request": row["request"],
                "system": next(message["content"] for message in messages if message["role"] == "system"),
                "input_ids": encoded["input_ids"],
                "prompt_len": encoded["prompt_len"],
                "evidence_texts": [item["text"] for item in (graph if config["retrieval"] == "lightrag" else evidence)],
            })
        (eval_dir / f"{config['id']}.json").write_text(json.dumps(eval_rows), encoding="utf-8")
        print(config["id"], "train", len(encoded_rows), "eval", len(eval_rows), flush=True)
    for spec in ("blog", "linkedin", "x", "joint"):
        files = list(train_dir.glob(f"{spec}__*.json"))
        sets = []
        loaded = {}
        for path in files:
            rows = json.loads(path.read_text(encoding="utf-8"))
            loaded[path] = rows
            sets.append({row["id"] for row in rows})
        if not sets:
            continue
        common = set.intersection(*sets)
        for path, rows in loaded.items():
            kept = [row for row in rows if row["id"] in common]
            path.write_text(json.dumps(kept), encoding="utf-8")
        dropped[f"{spec}_common"] = len(common)
    digest = hashlib.sha256(json.dumps(matrix).encode("utf-8")).hexdigest()
    (EXP / "metrics/prepare_summary.json").write_text(json.dumps({
        "configs": len(matrix),
        "matrix_sha256": digest,
        "dropped_over_cap": dropped,
        "posts": manifest_posts,
    }, indent=2), encoding="utf-8")
    print("prepare done", flush=True)


if __name__ == "__main__":
    main()
