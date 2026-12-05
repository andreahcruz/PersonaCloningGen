"""Build the shared mixed-context SFT prompts for the 1B and 3B proxy runs.

Dense retrieval and style examples are cached. LightRAG is optional and resumable:
pass --lightrag after the GPU benchmark so it does not compete with training.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import chromadb
from chromadb.config import Settings

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ADMITTED = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/config/admitted_documents.jsonl"
PERSONA = ROOT / "data/persona_profile.json"
CHROMA = ROOT / "host_finetune/output/chroma_lemkin_train_only"
RENDER_PATH = ROOT / "experiments/EXP-20261203-002-medium-alignment/config/render_context.py"
CACHE = EXP / "raw/retrieval_cache.json"
WORD = re.compile(r"[A-Za-z0-9$%']+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has", "its",
    "would", "could", "should", "their", "they", "them", "just", "more", "most", "will",
    "blog", "post", "style", "jason", "lemkin", "write", "saastr", "this", "that",
}
RECIPES = {
    "C0": {"profile": False, "style": False, "format": False, "dense": False, "lightrag": False},
    "C1": {"profile": True, "style": False, "format": False, "dense": False, "lightrag": False},
    "C2": {"profile": False, "style": True, "format": False, "dense": False, "lightrag": False},
    "C3": {"profile": False, "style": False, "format": True, "dense": False, "lightrag": False},
    "C4": {"profile": False, "style": False, "format": False, "dense": True, "lightrag": False},
    "C5": {"profile": False, "style": False, "format": False, "dense": False, "lightrag": True},
    "C6": {"profile": True, "style": True, "format": True, "dense": True, "lightrag": False},
    "C7": {"profile": True, "style": True, "format": True, "dense": False, "lightrag": True},
}


def load_render():
    spec = importlib.util.spec_from_file_location("render_context_v1", RENDER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render


def content_words(text: str) -> set[str]:
    return {word.casefold() for word in WORD.findall(text or "") if word.casefold() not in STOP and len(word) > 3}


def subject(body: str) -> str:
    words = []
    for word in WORD.findall(body or ""):
        if word.casefold() in STOP or len(word) <= 2:
            continue
        words.append(word)
        if len(words) == 8:
            break
    return " ".join(words)


def request_for_train(row: dict) -> str:
    medium = row["medium"]
    if medium == "blog" and row.get("title"):
        return f"Write a blog post about: {row['title']}"
    label = {"x": "an X post", "linkedin": "a LinkedIn post", "blog": "a blog post"}[medium]
    return f"Write {label} about: {subject(row['body'])}"


def blocked_groups() -> set[str]:
    blocked = set()
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") in {"validation", "test"} and row.get("group_id"):
                blocked.add(row["group_id"])
    return blocked


def profile_text() -> str:
    raw = json.loads(PERSONA.read_text(encoding="utf-8"))
    words = ", ".join(raw["vocabulary_tendencies"]["top_50_content_words"][:20])
    framing = ", ".join(raw["favorite_framing"]["favorite_framing_phrases"][:8])
    themes = ", ".join(raw["favorite_themes"]["top_content_words_and_bigrams"][:12])
    return (
        "This is a profile of Jason Lemkin's writing, not a source of facts.\n"
        f"Characteristic words: {words}.\n"
        f"Framing he often uses: {framing}.\n"
        f"Recurring themes: {themes}."
    )


def clip(text: str, words: int) -> str:
    return " ".join((text or "").split()[:words])


def supports(target: str, evidence: str) -> bool:
    left = content_words(target)
    right = content_words(evidence)
    if len(left & right) >= 2:
        return True
    left_numbers = set(re.findall(r"\d[\d,]*(?:\.\d+)?%?", target or ""))
    right_numbers = set(re.findall(r"\d[\d,]*(?:\.\d+)?%?", evidence or ""))
    return bool(left_numbers & right_numbers)


def dense_hits(collection, embed_query, query: str, medium: str, blocked: set[str], target: str) -> list[dict]:
    from host_finetune.train_only_index import query_excerpts

    vector = embed_query(query, cpu=True)
    where = {"$and": [{"split": "train"}, {"medium": medium}]}
    try:
        hits = query_excerpts(collection, vector, 8, where=where)
    except Exception:
        hits = query_excerpts(collection, vector, 8, where={"split": "train"})
    kept = []
    for hit in hits:
        if hit.get("medium") not in {None, medium}:
            continue
        if hit.get("group_id") in blocked:
            continue
        text = clip(hit.get("text") or "", 120)
        if not text or not supports(target, text):
            continue
        kept.append({
            "source_id": hit.get("id") or hit.get("group_id"),
            "text": text,
            "group_id": hit.get("group_id"),
            "date": "unspecified",
            "role": "optional",
        })
        if len(kept) == 2:
            break
    return kept


def style_example(pool: list[dict], row: dict, blocked: set[str]) -> dict | None:
    target_words = content_words(row.get("body") or row.get("request") or "")
    best = None
    best_score = -1
    for candidate in pool:
        if candidate["medium"] != row["medium"] or candidate["group_id"] == row.get("group_id"):
            continue
        if candidate["group_id"] in blocked:
            continue
        score = len(target_words & content_words(candidate["body"]))
        if score > best_score:
            best = candidate
            best_score = score
    if best is None:
        return None
    return {"source_id": best["id"], "text": clip(best["body"], 70)}


def render_example(render, row: dict, flags: dict, profile: str, format_text: str, evidence: list[dict], graph: list[dict], style: dict | None) -> list[dict]:
    from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS

    contract = {"medium": row["medium"]}
    limit = PLATFORM_CHAR_LIMITS.get(row["medium"])
    if limit:
        contract["character_limit"] = limit
    payload = {
        "schema": "generator-context.v1",
        "request": row["request"],
        "medium_contract": contract,
        "persona_guidance": profile if flags["profile"] else "",
        "style_examples": [style] if flags["style"] and style else [],
        "factual_evidence": evidence if flags["dense"] else [],
        "graph_propositions": graph if flags["lightrag"] else [],
    }
    messages = render(payload)
    if flags["format"]:
        addition = "Format instructions\n" + format_text
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] = messages[0]["content"] + "\n\n" + addition
        else:
            messages.insert(0, {"role": "system", "content": addition})
    return messages


def load_cache() -> dict:
    if CACHE.is_file():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    return {"dense": {}, "lightrag": {}}


def save_cache(cache: dict) -> None:
    CACHE.write_text(json.dumps(cache), encoding="utf-8")


def lightrag_lines(query: str, blocked: set[str]) -> list[dict]:
    from host_finetune.checkpoint250_pipeline import EXPANDED_LIGHTRAG
    from host_finetune.lightrag_backend import query_documents_sync

    payload = query_documents_sync(
        query,
        EXPANDED_LIGHTRAG,
        "hybrid",
        base_url="http://127.0.0.1:11434",
        evidence_budget=2,
        max_per_source=1,
        top_k=12,
    )
    lines = []
    for hit in payload.get("hits") or []:
        group = hit.get("group_id")
        if group in blocked:
            continue
        text = clip(hit.get("text") or "", 80)
        if text:
            lines.append({"source_id": hit.get("id") or "lightrag", "text": text})
    relations = payload.get("relationships") or {}
    accepted = relations.get("accepted") if isinstance(relations, dict) else []
    for relation in (accepted or [])[:3]:
        if not isinstance(relation, dict):
            continue
        text = clip(str(relation.get("prompt_fact") or relation.get("support_span") or ""), 40)
        if text:
            lines.append({"source_id": relation.get("source_id") or "relationship", "text": text})
    return lines[:4]


def validation_bodies() -> dict[str, str]:
    wanted = {spec["id"] for spec in json.loads((EXP / "raw/proxy_prompts.json").read_text(encoding="utf-8"))}
    found = {}
    with ADMITTED.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("id") in wanted:
                found[row["id"]] = row.get("body") or ""
    return found


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    run_lightrag = "--lightrag" in sys.argv
    render = load_render()
    from host_finetune.canonical_embeddings import embed_query
    from host_finetune.medium_guidance import _FORMAT

    prompts = json.loads((EXP / "raw/proxy_prompts.json").read_text(encoding="utf-8"))
    pool = json.loads((EXP / "raw/proxy_train_pool.json").read_text(encoding="utf-8"))
    hidden = validation_bodies()
    blocked = blocked_groups()
    profile = profile_text()
    cache = load_cache()
    client = chromadb.PersistentClient(path=str(CHROMA), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection("lemkin_train_only")
    train_rows = []
    for row in pool:
        train_rows.append({
            "split_role": "train",
            "id": row["id"],
            "group_id": row["group_id"],
            "medium": row["medium"],
            "recipe": row["recipe"],
            "request": request_for_train(row),
            "output": row["body"],
            "target_for_support": row["body"],
        })
    eval_rows = []
    for prompt in prompts:
        for recipe in RECIPES:
            eval_rows.append({
                "split_role": "eval",
                "id": prompt["id"],
                "group_id": prompt["group_id"],
                "medium": prompt["medium"],
                "recipe": recipe,
                "request_id": prompt["request_id"],
                "kind": prompt["kind"],
                "request": prompt["request"],
                "output": "",
                "target_for_support": hidden.get(prompt["id"], ""),
            })
    built = []
    unsupported = []
    for index, row in enumerate(train_rows + eval_rows):
        flags = RECIPES[row["recipe"]]
        evidence = []
        graph = []
        if flags["dense"] or flags["lightrag"]:
            key = f"{row['medium']}|{row['request']}"
        else:
            key = ""
        if flags["dense"]:
            if key not in cache["dense"]:
                cache["dense"][key] = dense_hits(
                    collection, embed_query, row["request"], row["medium"], blocked | {row["group_id"]}, row["target_for_support"],
                )
                if index % 5 == 0:
                    save_cache(cache)
            evidence = cache["dense"][key]
            if not evidence:
                unsupported.append({"id": row["id"], "recipe": row["recipe"], "request": row["request"][:180]})
        if flags["lightrag"]:
            if run_lightrag and key not in cache["lightrag"]:
                started = time.perf_counter()
                cache["lightrag"][key] = lightrag_lines(row["request"], blocked | {row["group_id"]})
                save_cache(cache)
                print(json.dumps({
                    "lightrag_cached": len(cache["lightrag"]),
                    "lines": len(cache["lightrag"][key]),
                    "seconds": round(time.perf_counter() - started, 1),
                    "request": row["request"][:80],
                }), flush=True)
            graph = cache["lightrag"].get(key) or []
            if run_lightrag and not graph:
                unsupported.append({"id": row["id"], "recipe": row["recipe"], "backend": "lightrag", "request": row["request"][:180]})
        style = style_example(pool, row, blocked) if flags["style"] else None
        messages = render_example(render, row, flags, profile, _FORMAT[row["medium"]], evidence, graph, style)
        built.append({
            **{key: row[key] for key in row if key != "target_for_support"},
            "messages": messages,
            "dense_sources": [item.get("source_id") for item in evidence],
            "graph_sources": [item.get("source_id") for item in graph],
            "style_source": None if style is None else style.get("source_id"),
            "lightrag_ready": (not flags["lightrag"]) or bool(graph),
        })
    save_cache(cache)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B-Instruct", local_files_only=True)
    kept = []
    dropped = []
    for row in built:
        if row["split_role"] != "train":
            kept.append(row)
            continue
        messages = list(row["messages"]) + [{"role": "assistant", "content": row["output"]}]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=True)
        ids = encoded["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        length = len(ids)
        row["token_length"] = length
        if length > 2048:
            dropped.append({"id": row["id"], "recipe": row["recipe"], "tokens": length})
            continue
        kept.append(row)
    (EXP / "raw/proxy_sft.json").write_text(json.dumps(kept), encoding="utf-8")
    preview = [row for row in kept if row["split_role"] == "train"][:6]
    (EXP / "metrics/prompt_preview.json").write_text(json.dumps([{
        "id": row["id"],
        "recipe": row["recipe"],
        "medium": row["medium"],
        "token_length": row.get("token_length"),
        "messages": row["messages"],
        "output_words": len((row.get("output") or "").split()),
    } for row in preview], indent=2), encoding="utf-8")
    persona_hash = hashlib.sha256(PERSONA.read_bytes()).hexdigest()
    summary = {
        "rows": len(kept),
        "train_rows": sum(row["split_role"] == "train" for row in kept),
        "eval_rows": sum(row["split_role"] == "eval" for row in kept),
        "dropped_over_2048": dropped,
        "unsupported": unsupported[:30],
        "unsupported_count": len(unsupported),
        "lightrag_ran": run_lightrag,
        "persona_sha256": persona_hash,
        "chroma_count": collection.count(),
        "dense_queries": len(cache["dense"]),
        "lightrag_queries": len(cache["lightrag"]),
    }
    (EXP / "metrics/proxy_sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
