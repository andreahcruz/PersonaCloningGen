"""Select fresh validation prompts and cache inference context.

Retrieval uses the user request only. The hidden source post is not a
relevance filter. Group, id, and long verbatim overlap with that post are
excluded. Dense and LightRAG share a 240-word evidence budget.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ADMITTED,
    ADAPTER,
    EVIDENCE_WORD_BUDGET,
    EXPECTED_DIR_HASH,
    EXPECTED_WEIGHT_HASH,
    EXP,
    PROVISIONAL_CAPS,
    ROOT,
    SEED,
    STYLE_WORDS,
    TOTAL_LIMIT,
    directory_hash,
    matrix,
    record_runtime,
    render_messages,
    sha256_file,
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261203-002-medium-alignment/config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from host_finetune.medium_guidance import _FORMAT  # noqa: E402
from prepare_proxy_sft import clip, content_words, profile_text, supports  # noqa: E402

PILOT_ALREADY = {
    "blog:2138", "blog:3283", "blog:2802",
    "linkedin:14", "linkedin:53", "linkedin:150",
    "x:15", "x:33", "x:16",
}
FACT_RE = re.compile(
    r"\$|\b\d+(?:\.\d+)?\s*%|\b(?:arr|ipo|acquisition|revenue|valuation|billion|million)\b|\b20\d{2}\b",
    re.I,
)
OPINION_RE = re.compile(
    r"\b(?:should|shouldn't|shouldn’t|never|always|wrong|myth|stop|enough|mistake|don't|don’t|why)\b",
    re.I,
)
RELATION_RE = re.compile(r"\bvs\.?\b|\bversus\b|\bcompared\b|\bbetween\b|\balong with\b", re.I)
FAMILIAR_RE = re.compile(
    r"\b(?:saas|arr|churn|hiring|sales|customer|pricing|founder|quota|retention|fundraising|pipeline|nrr|cac)\b",
    re.I,
)
CATEGORIES = ("fact", "relation", "opinion", "familiar", "unfamiliar")
PANELS = (("round1", 1), ("round2", 2), ("round3", 3))


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").casefold()).split())


def slug(url: str) -> str:
    path = (url or "").split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    return norm(path.replace("-", " "))


def verify_checkpoint() -> dict:
    weight = ADAPTER / "adapter_model.safetensors"
    if not weight.is_file():
        raise SystemExit(f"missing Joint735 weights: {weight}")
    head = weight.read_bytes()[:80]
    if head.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise SystemExit("Joint735 weights are a Git LFS pointer")
    started = time.perf_counter()
    found_dir = directory_hash(ADAPTER)
    found_weight = sha256_file(weight)
    if found_dir != EXPECTED_DIR_HASH or found_weight != EXPECTED_WEIGHT_HASH:
        raise SystemExit(f"checkpoint mismatch dir={found_dir} weight={found_weight}")
    identity = {
        "name": "Joint735",
        "also_called": "Improved DPO step 735. Nickname for the joint-curriculum 8B adapter. Not pass 2. Not interleaved step 3632. Not the rejected topic-DPO step 86.",
        "adapter_path": str(ADAPTER.relative_to(ROOT)).replace("\\", "/"),
        "adapter_directory_hash": found_dir,
        "adapter_weights_sha256": found_weight,
        "base_model": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "base_revision": "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec",
        "sft_lineage": [
            "fresh joint SFT step 120 (EXP-20261201-006-targeted-joint)",
            "interleaved SFT step 3632 (EXP-20261202-002-interleaved-sft/raw/interleaved/step_3632)",
        ],
        "dpo_lineage": "DPO for 735 packed rows from 740 context-free pairs, parent interleaved step 3632, lr 5e-7, beta 0.1",
        "checkpoint_id": "dpo-step735",
        "checkpoint_step": 735,
        "inference_backend": "transformers AutoModelForCausalLM 4-bit NF4 plus PeftModel.from_pretrained. Unsloth is not imported.",
        "quantization": "nf4 with double quantization",
        "compute_dtype": "bfloat16",
        "chat_template": "Llama 3.1 Instruct. One rendered template string, then tokenizer() with default special-token handling.",
        "generation": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.15,
            "do_sample": True,
            "eos_token_ids": [128001, 128008, 128009],
            "pad_token_id": 128009,
            "reliable_total_sequence_tokens": 4096,
        },
        "not_used": [
            "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter",
            "experiments/EXP-20261202-002-interleaved-sft/raw/interleaved/step_3632",
            "experiments/EXP-20261202-005-social-topic-dpo/raw/dpo/step_0086",
        ],
        "weights_modified": False,
    }
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/checkpoint_identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    record_runtime("verify_checkpoint", time.perf_counter() - started)
    print(json.dumps({"checkpoint": found_dir[:16], "weight": found_weight[:16]}), flush=True)
    return identity


def exclusion_norms() -> tuple[set[str], set[str]]:
    ids = set(PILOT_ALREADY)
    titles = set()
    pilot = ROOT / "experiments/EXP-20261204-002-arch-search/raw"
    for folder in ("eval_round1", "eval_round2"):
        directory = pilot / folder
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            for row in json.loads(path.read_text(encoding="utf-8")):
                if row.get("id"):
                    ids.add(row["id"])
                if row.get("request"):
                    titles.add(norm(row["request"].split(":", 1)[-1]))
    gold = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
    for line in gold.read_text(encoding="utf-8").splitlines():
        if line.strip():
            titles.add(norm(json.loads(line).get("topic") or ""))
    independent = ROOT / "experiments/EXP-20261203-001-independent-architecture-eval/INDEPENDENT_SAMPLE_MANIFEST.json"
    manifest = json.loads(independent.read_text(encoding="utf-8"))
    for row in manifest.get("requests") or []:
        titles.add(norm(row.get("title") or ""))
        prompt = row.get("prompt") or ""
        titles.add(norm(prompt.split(":", 1)[-1]))
        if row.get("source_id"):
            titles.add(slug(row["source_id"]))
    reserve = ROOT / "experiments/EXP-20261203-002-medium-alignment/NEW_PROTECTED_RESERVE.json"
    reserved = json.loads(reserve.read_text(encoding="utf-8"))
    for url in reserved.get("urls") or []:
        titles.add(slug(url))
    titles.discard("")
    return ids, titles


def load_admitted() -> tuple[list[dict], set[str], set[str]]:
    blocked_groups: set[str] = set()
    blocked_ids: set[str] = set()
    rows = []
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") in {"validation", "test"}:
                if row.get("group_id"):
                    blocked_groups.add(row["group_id"])
                if row.get("id"):
                    blocked_ids.add(row["id"])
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
                "url": row.get("url") or row.get("source_url") or row.get("link") or "",
            })
    return rows, blocked_groups, blocked_ids


def opening_topic(body: str) -> str | None:
    """A short grammatical subject from the post opening, not a stopword list."""
    text = " ".join((body or "").replace("\u00a0", " ").split())
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    topic = ""
    for part in parts[:3]:
        topic = f"{topic} {part}".strip()
        if len(topic.split()) >= 8:
            break
    words = topic.split()[:24]
    topic = " ".join(words).strip(" -")
    if len(content_words(topic)) < 3:
        return None
    return topic


def topic_for(row: dict) -> tuple[str | None, str | None]:
    title = (row.get("title") or "").strip()
    if len(content_words(title)) >= 3 and norm(title) not in {"a saas founder takeaway", "a sharp saas observation"}:
        return title, "title"
    opening = opening_topic(row.get("body") or "")
    if opening:
        return opening, "opening"
    return None, None


def categorize(topic: str) -> tuple[str, list[str]]:
    flags = []
    if FACT_RE.search(topic):
        flags.append("fact")
    if RELATION_RE.search(topic) or topic.count(",") >= 2:
        flags.append("relation")
    if OPINION_RE.search(topic):
        flags.append("opinion")
    if FAMILIAR_RE.search(topic):
        flags.append("familiar")
    if not flags:
        flags.append("unfamiliar")
    for name in CATEGORIES:
        if name in flags:
            return name, flags
    return "unfamiliar", flags


def select_prompts(rows: list[dict]) -> list[dict]:
    started = time.perf_counter()
    used_ids, used_titles = exclusion_norms()
    rng = random.Random(SEED)
    chosen = []
    for medium in ("blog", "linkedin", "x"):
        buckets = {name: [] for name in CATEGORIES}
        seen_groups = set()
        pool = [row for row in rows if row["split"] == "validation" and row["medium"] == medium]
        rng.shuffle(pool)
        for row in pool:
            if row["id"] in used_ids or row["group_id"] in seen_groups:
                continue
            topic, source = topic_for(row)
            if topic is None:
                continue
            folded = norm(topic)
            if folded in used_titles or slug(row.get("url") or "") in used_titles:
                continue
            primary, flags = categorize(topic)
            buckets[primary].append({
                "id": row["id"],
                "group_id": row["group_id"],
                "medium": medium,
                "topic": topic,
                "topic_source": source,
                "request": INSTRUCTION(medium, topic),
                "category": primary,
                "category_flags": flags,
                "split": "validation",
            })
            seen_groups.add(row["group_id"])
        picked_ids = set()
        shortfalls = {}
        for panel, per_bucket in PANELS:
            for name in CATEGORIES:
                take = [row for row in buckets[name] if row["id"] not in picked_ids][:per_bucket]
                if len(take) < per_bucket:
                    shortfalls.setdefault(panel, {})[name] = per_bucket - len(take)
                for row in take:
                    item = dict(row)
                    item["panel"] = panel
                    picked_ids.add(row["id"])
                    chosen.append(item)
            # Backfill this panel from leftover buckets, unfamiliar first.
            need = per_bucket * len(CATEGORIES) - sum(1 for row in chosen if row["medium"] == medium and row["panel"] == panel)
            if need:
                rest = []
                for name in ("unfamiliar", "familiar", "opinion", "relation", "fact"):
                    rest.extend(row for row in buckets[name] if row["id"] not in picked_ids)
                for row in rest[:need]:
                    item = dict(row)
                    item["panel"] = panel
                    item["backfill"] = True
                    picked_ids.add(row["id"])
                    chosen.append(item)
        calibration = None
        for name in ("fact", "opinion", "relation", "unfamiliar", "familiar"):
            for row in buckets[name]:
                if row["id"] not in picked_ids:
                    calibration = row
                    break
            if calibration:
                break
        if calibration:
            item = dict(calibration)
            item["panel"] = "calibration"
            chosen.append(item)
        print(json.dumps({
            "medium": medium,
            "available": {name: len(buckets[name]) for name in CATEGORIES},
            "shortfalls": shortfalls,
            "selected": sum(1 for row in chosen if row["medium"] == medium),
        }), flush=True)
    path = EXP / "raw/prompt_manifest.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    leaked = {"blog:3266", "blog:1015", "blog:2084", "blog:2057", "blog:2800"} & {row["id"] for row in chosen}
    if leaked:
        raise SystemExit(f"pilot prompts leaked into the new panel: {sorted(leaked)}")
    counts = {}
    for row in chosen:
        counts.setdefault(row["medium"], {}).setdefault(row["panel"], 0)
        counts[row["medium"]][row["panel"]] += 1
    for medium, panels in counts.items():
        if panels.get("round1", 0) < 5 or panels.get("round2", 0) < 10 or panels.get("round3", 0) < 15:
            raise SystemExit(f"panel shortfall for {medium}: {panels}")
    path.write_text("".join(json.dumps(row) + "\n" for row in chosen), encoding="utf-8")
    by_id = {row["id"]: row for row in rows}
    sources = []
    for row in chosen:
        source = by_id[row["id"]]
        sources.append({"id": row["id"], "medium": row["medium"], "body": source["body"]})
    (EXP / "raw/prompt_sources.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sources),
        encoding="utf-8",
    )
    record_runtime("select_prompts", time.perf_counter() - started, prompts=len(chosen))
    return chosen


def INSTRUCTION(medium: str, topic: str) -> str:
    from common import INSTRUCTIONS
    return INSTRUCTIONS[medium].format(topic=topic)


def cap_items(items: list[dict]) -> tuple[list[dict], dict]:
    kept = []
    used = 0
    truncated = False
    for item in items:
        words = (item.get("text") or "").split()
        room = EVIDENCE_WORD_BUDGET - used
        if room <= 0:
            truncated = True
            break
        copied = dict(item)
        if len(words) > room:
            copied["text"] = " ".join(words[:room])
            copied["truncated"] = True
            truncated = True
            kept.append(copied)
            used += room
            break
        copied["truncated"] = False
        copied["words"] = len(words)
        kept.append(copied)
        used += len(words)
    return kept, {"words": used, "truncated": truncated, "pieces": len(kept)}


def near_copy(text: str, body: str) -> bool:
    from host_finetune.train_only_index import longest_shared_word_span
    return longest_shared_word_span(text, body) >= 12


def dense_hits(collection, embed_query, row: dict, body: str, blocked_groups: set[str], blocked_ids: set[str]) -> dict:
    from host_finetune.train_only_index import query_excerpts

    vector = embed_query(row["request"], cpu=True)
    where = {"$and": [{"split": "train"}, {"medium": row["medium"]}]}
    try:
        hits = query_excerpts(collection, vector, 8, where=where)
    except Exception:
        hits = query_excerpts(collection, vector, 8, where={"split": "train"})
    dropped = []
    raw = []
    for hit in hits:
        identity = hit.get("id") or ""
        group = hit.get("group_id")
        if group in blocked_groups or group == row.get("group_id") or identity in blocked_ids or identity == row["id"]:
            dropped.append({"id": identity, "reason": "family"})
            continue
        if hit.get("medium") not in {None, row["medium"]}:
            dropped.append({"id": identity, "reason": "medium"})
            continue
        text = clip(hit.get("text") or "", 120)
        if not text:
            continue
        if near_copy(text, body):
            dropped.append({"id": identity, "reason": "near_copy_of_target"})
            continue
        raw.append({
            "source_id": identity or group,
            "group_id": group,
            "text": text,
            "medium": hit.get("medium") or row["medium"],
            "distance": hit.get("distance"),
            "request_overlap": len(content_words(row["request"]) & content_words(text)),
            "source_overlap_diagnostic": supports(body, text),
            "role": "optional",
            "date": "unspecified",
        })
        if len(raw) == 2:
            break
    kept, budget = cap_items(raw)
    return {
        "hits": kept,
        "dropped": dropped,
        "budget": budget,
        "unsupported": not any(item["request_overlap"] >= 2 for item in kept),
    }


def style_hit(row: dict, pool: list[dict], body: str, blocked_groups: set[str], blocked_ids: set[str]) -> dict | None:
    target = content_words(row["request"])
    ranked = []
    for candidate in pool:
        if candidate["medium"] != row["medium"]:
            continue
        if candidate["group_id"] in blocked_groups or candidate["group_id"] == row.get("group_id"):
            continue
        if candidate["id"] in blocked_ids or candidate["id"] == row["id"]:
            continue
        ranked.append((len(target & content_words(candidate["body"])), candidate))
    ranked.sort(key=lambda item: item[0], reverse=True)
    for score, candidate in ranked[:40]:
        text = clip(candidate["body"], STYLE_WORDS)
        if near_copy(text, body):
            continue
        return {
            "source_id": candidate["id"],
            "group_id": candidate["group_id"],
            "medium": candidate["medium"],
            "text": text,
            "request_overlap": score,
            "low_request_overlap": score < 2,
        }
    return None


def cache_dense_and_style(prompts: list[dict], rows: list[dict], blocked_groups: set[str], blocked_ids: set[str]) -> dict:
    import chromadb
    from chromadb.config import Settings
    from host_finetune.canonical_embeddings import embed_query

    started = time.perf_counter()
    path = EXP / "raw/context_cache.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    bodies = {row["id"]: row["body"] for row in rows}
    pool = [row for row in rows if row["split"] == "train"]
    collection = chromadb.PersistentClient(
        path=str(ROOT / "host_finetune/output/chroma_lemkin_train_only"),
        settings=Settings(anonymized_telemetry=False),
    ).get_collection("lemkin_train_only")
    profile = profile_text()
    cache["profile_text"] = profile
    cache["profile_sha256"] = __import__("hashlib").sha256((ROOT / "data/persona_profile.json").read_bytes()).hexdigest()
    cache["format_text"] = {medium: _FORMAT[medium] for medium in ("blog", "linkedin", "x")}
    cache.setdefault("prompts", {})
    for index, row in enumerate(prompts, start=1):
        slot = cache["prompts"].setdefault(row["id"], {})
        body = bodies[row["id"]]
        if "dense" not in slot:
            slot["dense"] = dense_hits(collection, embed_query, row, body, blocked_groups, blocked_ids)
        if "style" not in slot:
            slot["style"] = style_hit(row, pool, body, blocked_groups, blocked_ids)
        if index % 10 == 0:
            path.write_text(json.dumps(cache), encoding="utf-8")
            print(json.dumps({"dense_style": index, "of": len(prompts)}), flush=True)
    path.write_text(json.dumps(cache), encoding="utf-8")
    record_runtime("dense_and_style", time.perf_counter() - started, prompts=len(prompts))
    return cache


def cache_lightrag(prompts: list[dict], rows: list[dict], blocked_groups: set[str]) -> None:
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

    path = EXP / "raw/context_cache.json"
    cache = json.loads(path.read_text(encoding="utf-8"))
    bodies = {row["id"]: row["body"] for row in rows}
    pending = [row for row in prompts if "lightrag" not in cache["prompts"].get(row["id"], {})]
    started = time.perf_counter()
    if not pending:
        record_runtime("lightrag", 0, cached=len(prompts))
        return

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
            for index, row in enumerate(pending, start=1):
                slot = cache["prompts"].setdefault(row["id"], {})
                query_started = time.perf_counter()
                blocked = set(blocked_groups)
                if row.get("group_id"):
                    blocked.add(row["group_id"])
                try:
                    payload = await rag.aquery_data(
                        row["request"],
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
                    dropped = []
                    body = bodies[row["id"]]
                    for hit in normalized.get("hits") or []:
                        if hit.get("group_id") in blocked:
                            dropped.append({"id": hit.get("id"), "reason": "family"})
                            continue
                        text = clip(hit.get("text") or "", 80)
                        if not text:
                            continue
                        if near_copy(text, body):
                            dropped.append({"id": hit.get("id"), "reason": "near_copy_of_target"})
                            continue
                        lines.append({
                            "source_id": hit.get("id") or hit.get("source_id"),
                            "group_id": hit.get("group_id"),
                            "text": text,
                            "medium": hit.get("medium") or hit.get("source_medium"),
                            "request_overlap": len(content_words(row["request"]) & content_words(text)),
                            "source_overlap_diagnostic": supports(body, text),
                            "kind": "chunk",
                        })
                    for item in (relationships.get("accepted") or [])[:2]:
                        text = clip(item.get("prompt_fact") or item.get("support_span") or "", 40)
                        if not text or near_copy(text, body):
                            continue
                        lines.append({
                            "source_id": item.get("source_id"),
                            "text": text,
                            "medium": item.get("medium"),
                            "request_overlap": len(content_words(row["request"]) & content_words(text)),
                            "source_overlap_diagnostic": supports(body, text),
                            "kind": "relationship",
                        })
                    kept, budget = cap_items(lines[:4])
                    slot["lightrag"] = {
                        "hits": kept,
                        "dropped": dropped,
                        "budget": budget,
                        "unsupported": not any(item["request_overlap"] >= 2 for item in kept),
                        "status": normalized.get("status"),
                        "seconds": round(time.perf_counter() - query_started, 3),
                    }
                except Exception as exc:
                    slot["lightrag"] = {
                        "hits": [],
                        "dropped": [],
                        "budget": {"words": 0, "truncated": False, "pieces": 0},
                        "unsupported": True,
                        "error": str(exc)[:500],
                        "seconds": round(time.perf_counter() - query_started, 3),
                    }
                path.write_text(json.dumps(cache), encoding="utf-8")
                print(json.dumps({"lightrag": index, "of": len(pending), "id": row["id"], "seconds": slot["lightrag"]["seconds"]}), flush=True)
        finally:
            await rag.finalize_storages()

    asyncio.run(run())
    import subprocess
    subprocess.run(["ollama", "stop", "llama3.1:latest"], check=False, capture_output=True)
    record_runtime("lightrag", time.perf_counter() - started, queries=len(pending))


def render_all(prompts: list[dict]) -> dict:
    from transformers import AutoTokenizer
    from common import BASE, REVISION

    started = time.perf_counter()
    cache = json.loads((EXP / "raw/context_cache.json").read_text(encoding="utf-8"))
    profile = cache["profile_text"]
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    rendered_dir = EXP / "raw/rendered"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    heaviest = {medium: 0 for medium in ("blog", "linkedin", "x")}
    for config in matrix():
        rows = []
        for prompt in prompts:
            if prompt["medium"] not in config["mediums"]:
                continue
            slot = cache["prompts"][prompt["id"]]
            evidence = (slot.get("dense") or {}).get("hits") or []
            graph = (slot.get("lightrag") or {}).get("hits") or []
            messages, sections = render_messages(prompt, config, profile, evidence, graph, slot.get("style"))
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(rendered, add_special_tokens=True, truncation=False)
            ids = encoded["input_ids"]
            nospecial = tokenizer(rendered, add_special_tokens=False, truncation=False)["input_ids"]
            record = {
                "id": prompt["id"],
                "medium": prompt["medium"],
                "panel": prompt["panel"],
                "category": prompt["category"],
                "request": prompt["request"],
                "messages": messages,
                "sections": sections,
                "prompt_tokens": len(ids),
                "prompt_tokens_without_extra_special": len(nospecial),
                "double_bos": bool(ids[:2] == [128000, 128000]) if len(ids) >= 2 else False,
                "evidence_words": len(sections["evidence"].split()) if sections["evidence"] else 0,
                "evidence_ids": [item.get("source_id") for item in (evidence if config["retrieval"] == "dense" else graph if config["retrieval"] == "lightrag" else [])],
                "style_id": (slot.get("style") or {}).get("source_id") if config["style"] else None,
                "retrieval_unsupported": (slot.get("dense") if config["retrieval"] == "dense" else slot.get("lightrag") if config["retrieval"] == "lightrag" else {}) .get("unsupported"),
            }
            rows.append(record)
            heaviest[prompt["medium"]] = max(heaviest[prompt["medium"]], record["prompt_tokens"])
            stats.append({
                "config_id": config["id"],
                "prompt_id": prompt["id"],
                "medium": prompt["medium"],
                "panel": prompt["panel"],
                "prompt_tokens": record["prompt_tokens"],
                "evidence_words": record["evidence_words"],
                "retrieval": config["retrieval"],
            })
        (rendered_dir / f"{config['id']}.json").write_text(json.dumps(rows), encoding="utf-8")
    caps = dict(PROVISIONAL_CAPS)
    notes = []
    for medium, cap in list(caps.items()):
        room = TOTAL_LIMIT - heaviest[medium] - 8
        if cap > room:
            caps[medium] = max(32, room)
            notes.append(f"{medium} ceiling reduced from {cap} to {caps[medium]} because the heaviest prompt is {heaviest[medium]} tokens")
    config = {
        "locked": False,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
        "do_sample": True,
        "eos_token_ids": [128001, 128008, 128009],
        "pad_token_id": 128009,
        "total_sequence_limit": TOTAL_LIMIT,
        "max_new_tokens": caps,
        "seed": SEED,
        "heaviest_prompt_tokens": heaviest,
        "adjustments": notes,
        "evidence_word_budget": EVIDENCE_WORD_BUDGET,
        "tokenization": "apply_chat_template(tokenize=False) then tokenizer() defaults",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/generation_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (EXP / "metrics/prompt_tokens.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    record_runtime("render", time.perf_counter() - started, prompts=len(stats))
    print(json.dumps({"heaviest": heaviest, "caps": caps, "adjustments": notes}), flush=True)
    return config


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in {"verify", "all"}:
        verify_checkpoint()
    if stage == "verify":
        return
    manifest = EXP / "raw/prompt_manifest.jsonl"
    rows, blocked_groups, blocked_ids = load_admitted()
    if not manifest.is_file() or "--rebuild-prompts" in sys.argv:
        (EXP / "raw").mkdir(parents=True, exist_ok=True)
        (EXP / "raw/retrieval_exclusions.json").write_text(json.dumps({
            "blocked_validation_test_groups": len(blocked_groups),
            "blocked_validation_test_ids": len(blocked_ids),
            "note": "Validation and test families are excluded from retrieval. They are not retrieval targets.",
        }), encoding="utf-8")
        prompts = select_prompts(rows)
    else:
        prompts = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if stage == "prompts":
        return
    if stage in {"retrieve", "all"}:
        cache_dense_and_style(prompts, rows, blocked_groups, blocked_ids)
        cache_lightrag(prompts, rows, blocked_groups)
    if stage in {"render", "all"}:
        render_all(prompts)


if __name__ == "__main__":
    main()
