"""Bounded conditioned generation on multitask DPO pass 2. Does not train."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    ADAPTER,
    BASE,
    CLOSEOUT,
    EOS_IDS,
    EXP,
    EXPECTED_ADAPTER,
    ROOT,
    MAX_NEW_TOKENS,
    PAD_ID,
    PILOT_IDS,
    PROMPT_TOKEN_BUDGET,
    REPETITION_PENALTY,
    REVISION,
    SMOKE_IDS,
    TEMPERATURE,
    TOP_P,
    append_jsonl,
    boundary_report,
    dir_hash,
    instruction_for,
    load_topics,
    messages_for,
    read_jsonl,
    render_prompt,
    sha256_file,
    sha256_text,
)
from host_finetune.train_only_index import format_factual_excerpts, longest_shared_word_span

OUT = EXP / "raw/runs.jsonl"
DECISION = EXP / "metrics/placement_decision.json"
PREFERENCE = ["system", "notes", "before"]


def resources() -> dict:
    torch.cuda.synchronize()
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip().split(",")]
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "nvidia_used_mib": used,
        "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
    }


def done_keys() -> set[str]:
    return {row.get("key") for row in read_jsonl(OUT)}


def persona_block() -> str:
    from generate import load_persona, summarize_persona

    text = summarize_persona(load_persona(ROOT / "data/persona_profile.json")).strip()
    return "Structured persona profile:\n" + text


def format_block() -> str:
    from generate import format_spec_to_prompt, load_format_spec

    spec = load_format_spec(ROOT / "formats/format_specs.yaml", "blog_draft")
    return format_spec_to_prompt(spec).strip()


def pack(tokenizer, placement: str, title: str, headers: list[str], hits: list[str], trailers: list[str]) -> dict:
    kept_hits = [text for text in hits if text and text.strip()]
    kept_trailers = [text for text in trailers if text and text.strip()]
    dropped_hits = 0
    dropped_trailers = 0
    while True:
        parts = [text for text in headers if text and text.strip()]
        if kept_hits:
            parts.append(format_factual_excerpts(kept_hits))
        parts.extend(kept_trailers)
        context = "\n\n".join(parts).strip()
        if placement == "canonical":
            messages = messages_for("canonical", title, "")
        elif not context:
            return {"within_budget": False, "dropped_hits": dropped_hits, "dropped_trailers": dropped_trailers, "reason": "empty_context"}
        else:
            messages = messages_for(placement, title, context)
        prompt, ids = render_prompt(tokenizer, messages)
        if len(ids) <= PROMPT_TOKEN_BUDGET:
            return {
                "within_budget": True,
                "messages": messages,
                "prompt": prompt,
                "ids": ids,
                "dropped_hits": dropped_hits,
                "dropped_trailers": dropped_trailers,
                "evidence_text": "\n\n".join(kept_hits),
                "context": context,
            }
        if kept_trailers:
            kept_trailers.pop()
            dropped_trailers += 1
            continue
        if kept_hits:
            kept_hits.pop()
            dropped_hits += 1
            continue
        return {
            "within_budget": False,
            "prompt_tokens": len(ids),
            "dropped_hits": dropped_hits,
            "dropped_trailers": dropped_trailers,
            "reason": "headers_exceed_prompt_budget",
        }


def load_model():
    if dir_hash(ADAPTER) != EXPECTED_ADAPTER:
        raise SystemExit("adapter hash mismatch")
    if "unsloth" in sys.modules:
        raise SystemExit("unsloth was imported before generation")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
    tokenizer.model_max_length = 10**9
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_list = [eos] if isinstance(eos, int) else list(eos)
    if sorted(eos_list) != sorted(EOS_IDS):
        raise SystemExit(f"EOS configuration is {eos_list}, expected {EOS_IDS}")
    if model.generation_config.min_new_tokens not in (None, 0):
        raise SystemExit(f"minimum length is set: {model.generation_config.min_new_tokens}")
    if tokenizer.eos_token_id != PAD_ID:
        raise SystemExit(f"pad/eos token is {tokenizer.eos_token_id}, expected {PAD_ID}")
    return model, tokenizer


def generate_one(model, tokenizer, ids: list[int], seed: int) -> dict:
    set_seed(seed)
    input_ids = torch.tensor([ids], device=model.device)
    attention = torch.ones_like(input_ids)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=PAD_ID,
            eos_token_id=EOS_IDS,
        )
    elapsed = time.perf_counter() - started
    new_ids = output[0][input_ids.shape[1]:].tolist()
    reason = "eos" if new_ids and new_ids[-1] in set(EOS_IDS) else ("length" if len(new_ids) >= MAX_NEW_TOKENS else "other")
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    usage = resources()
    return {
        "answer": answer,
        "prompt_tokens": int(input_ids.shape[1]),
        "generated_tokens": len(new_ids),
        "last_token_id": new_ids[-1] if new_ids else None,
        "stop_reason": reason,
        "seconds": round(elapsed, 3),
        "new_ids": new_ids,
        "input_ids": ids,
        **usage,
    }


def store(row: dict) -> None:
    append_jsonl(OUT, row)
    print(f"stored {row['key']} tokens={row.get('generated_tokens')} stop={row.get('stop_reason')} prompt={row.get('prompt_tokens')}", flush=True)


def memory_abort(row: dict) -> bool:
    return row.get("shared_mib", 0) > 0 or row.get("nvidia_used_mib", 0) >= 16000


def reuse_title_only(found: set[str]) -> None:
    panel = {}
    for row in read_jsonl(CLOSEOUT / "raw/runs.jsonl"):
        if row.get("phase") == "panel" and row.get("config") == "A" and row.get("ceiling") == MAX_NEW_TOKENS:
            panel[row["prompt_id"]] = row
    topics = load_topics(PILOT_IDS)
    for prompt_id in PILOT_IDS:
        key = f"component:{prompt_id}:ft_only"
        if key in found:
            continue
        source = panel[prompt_id]
        title = topics[prompt_id]["title"]
        if source.get("instruction") != instruction_for(title):
            raise SystemExit(f"cached title-only instruction does not match {prompt_id}")
        if int(source.get("seed")) != int(topics[prompt_id]["seed"]):
            raise SystemExit(f"cached seed does not match {prompt_id}")
        store({
            "phase": "component",
            "key": key,
            "condition": "ft_only",
            "placement": "canonical",
            "prompt_id": prompt_id,
            "title": title,
            "seed": int(source["seed"]),
            "instruction": source["instruction"],
            "answer": source["answer"],
            "prompt_tokens": source["prompt_tokens"],
            "generated_tokens": source["generated_tokens"],
            "last_token_id": source["last_token_id"],
            "stop_reason": source["stop_reason"],
            "seconds": source.get("seconds"),
            "peak_allocated_mib": source.get("peak_allocated_mib"),
            "nvidia_used_mib": source.get("nvidia_used_mib"),
            "reused_from": f"EXP-20261130-001 panel {source['key']}",
            "evidence_text": "",
            "adapter_hash": EXPECTED_ADAPTER,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "repetition_penalty": REPETITION_PENALTY,
            "max_new_tokens": MAX_NEW_TOKENS,
        })
        found.add(key)


def run_packed(model, tokenizer, found: set[str], *, phase: str, key: str, condition: str, placement: str, topic: dict, headers: list[str], hits: list[str], trailers: list[str], evidence_text: str | None = None) -> bool:
    if key in found:
        return True
    packed = pack(tokenizer, placement, topic["title"], headers, hits, trailers)
    if not packed.get("within_budget"):
        store({
            "phase": phase, "key": key, "condition": condition, "placement": placement,
            "prompt_id": topic["prompt_id"], "title": topic["title"], "seed": int(topic["seed"]),
            "status": "refused_context_budget", "within_budget": False, **{k: packed.get(k) for k in ("dropped_hits", "dropped_trailers", "reason", "prompt_tokens")},
            "adapter_hash": EXPECTED_ADAPTER,
        })
        found.add(key)
        return True
    result = generate_one(model, tokenizer, packed["ids"], int(topic["seed"]))
    prompt = packed["prompt"]
    boundaries = boundary_report(tokenizer, prompt, packed["ids"])
    row = {
        "phase": phase,
        "key": key,
        "condition": condition,
        "placement": placement,
        "prompt_id": topic["prompt_id"],
        "title": topic["title"],
        "seed": int(topic["seed"]),
        "messages": packed["messages"],
        "rendered_prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "boundaries": boundaries,
        "dropped_hits": packed["dropped_hits"],
        "dropped_trailers": packed["dropped_trailers"],
        "evidence_text": evidence_text if evidence_text is not None else packed["evidence_text"],
        "adapter_hash": EXPECTED_ADAPTER,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "repetition_penalty": REPETITION_PENALTY,
        "max_new_tokens": MAX_NEW_TOKENS,
        "assistant_prefill": False,
        "truncation": False,
        **result,
    }
    store(row)
    found.add(key)
    if memory_abort(row):
        store({"phase": "abort", "key": f"abort:{key}", "reason": "gpu memory left the dedicated card", "after": key})
        return False
    return True


def compatibility(model, tokenizer, found: set[str], excerpt: str) -> bool:
    from common import informational_notes

    topics = load_topics(SMOKE_IDS)
    notes = informational_notes(excerpt)
    wrapper = format_factual_excerpts([excerpt])
    plan = [
        ("before", "before", [wrapper], excerpt),
        ("system", "system", [wrapper], excerpt),
        ("notes", "notes", [notes], excerpt),
    ]
    for prompt_id in SMOKE_IDS:
        topic = topics[prompt_id]
        for condition, placement, blocks, evidence in plan:
            key = f"compatibility:{prompt_id}:{condition}"
            ok = run_packed(
                model, tokenizer, found,
                phase="compatibility", key=key, condition=condition, placement=placement,
                topic=topic, headers=blocks, hits=[], trailers=[], evidence_text=evidence,
            )
            if not ok:
                return False
    return True


def choose_placement(excerpt: str) -> dict:
    import importlib.util

    score_path = Path(__file__).resolve().parent / "score.py"
    spec = importlib.util.spec_from_file_location("integration_score", score_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from host_finetune.voice_distance import PERSPECTIVE_FEATURE_NAMES, STYLE_FEATURE_NAMES, load_reference_texts, reference_profile

    blogs = load_reference_texts(40)["blog"]
    style = reference_profile(blogs, STYLE_FEATURE_NAMES)
    perspective = reference_profile(blogs, PERSPECTIVE_FEATURE_NAMES)
    rows = [module.score_row(row, style, perspective) for row in read_jsonl(OUT) if row.get("phase") == "compatibility" and row.get("answer")]
    baseline = {}
    for row in read_jsonl(CLOSEOUT / "metrics/scored.jsonl"):
        if row.get("phase") == "smoke" and row.get("config") == "A" and row.get("prompt_id") in SMOKE_IDS:
            baseline[row["prompt_id"]] = row
    grouped = {}
    for row in rows:
        grouped.setdefault(row["condition"], []).append(row)
    report = {}
    functional = []
    for condition, items in grouped.items():
        topic_values = [item["topic_coverage"] for item in items if item["topic_coverage"] is not None]
        perspective_delta = []
        style_delta = []
        for item in items:
            base = baseline.get(item["prompt_id"])
            if not base:
                continue
            perspective_delta.append(abs(item["perspective"] - base["perspective"]))
            style_delta.append(abs(item["full_style"] - base["full_style"]))
        summary = {
            "n": len(items),
            "continues": sum(bool(item["continues_excerpt"]) for item in items),
            "incomplete": sum(bool(item["high_confidence_incomplete"]) for item in items),
            "mean_topic": sum(topic_values) / len(topic_values) if topic_values else None,
            "mean_abs_perspective_delta": sum(perspective_delta) / len(perspective_delta) if perspective_delta else None,
            "mean_abs_style_delta": sum(style_delta) / len(style_delta) if style_delta else None,
            "mean_words": sum(item["words"] for item in items) / len(items),
            "copied_8": sum(bool(item["copied_8_words"]) for item in items),
        }
        ok = (
            summary["n"] == 4
            and summary["continues"] == 0
            and summary["incomplete"] < 4
            and summary["mean_topic"] is not None
            and summary["mean_topic"] >= 0.70
        )
        summary["functional"] = ok
        report[condition] = summary
        if ok:
            functional.append(condition)

    def sort_key(condition: str):
        info = report[condition]
        return (
            info["mean_abs_perspective_delta"] if info["mean_abs_perspective_delta"] is not None else 99,
            info["mean_abs_style_delta"] if info["mean_abs_style_delta"] is not None else 99,
            info["incomplete"],
            PREFERENCE.index(condition),
        )

    selected = sorted(functional, key=sort_key)[0] if functional else None
    decision = {
        "selected_placement": selected,
        "functional": functional,
        "preference_order": PREFERENCE,
        "rule": "Functional means no excerpt continuation, fewer than four high-confidence incomplete endings, and mean topic coverage at least 0.70. Among functional placements, choose the smallest absolute perspective movement from the stored title-only smoke arm, then style movement, then fewer incomplete endings, then system, notes, before.",
        "conditions": report,
        "excerpt_sha256": sha256_text(excerpt),
    }
    DECISION.parent.mkdir(parents=True, exist_ok=True)
    DECISION.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    return decision


def component_and_combined(model, tokenizer, found: set[str], placement: str, retrieval: dict) -> bool:
    topics = load_topics(PILOT_IDS)
    strata = {prompt_id: topic["stratum"] for prompt_id, topic in topics.items()}
    if sorted(strata) != sorted(PILOT_IDS):
        raise SystemExit("pilot topic set changed")
    counts = {}
    for stratum in strata.values():
        counts[stratum] = counts.get(stratum, 0) + 1
    if counts.get("conventional") != 4 or counts.get("dear_saastr") != 4:
        raise SystemExit(f"pilot format balance is {counts}")
    persona = persona_block()
    format_text = format_block()
    (EXP / "raw/component_texts.json").write_text(json.dumps({
        "persona_sha256": sha256_text(persona),
        "format_sha256": sha256_text(format_text),
        "persona": persona,
        "format": format_text,
        "persona_profile_sha256": sha256_file(ROOT / "data/persona_profile.json"),
        "format_spec_sha256": sha256_file(ROOT / "formats/format_specs.yaml"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    dense = retrieval.get("dense") or {}
    graph = retrieval.get("lightrag") or {}
    dense_ready = retrieval.get("dense_identity", {}).get("status") == "ready"
    graph_ready = retrieval.get("lightrag_identity", {}).get("status") in {"ready", "partial"}
    for prompt_id in PILOT_IDS:
        topic = topics[prompt_id]
        jobs = [
            ("persona", [persona], [], [], persona),
            ("format", [format_text], [], [], format_text),
        ]
        dense_key = f"component:{prompt_id}:dense"
        if dense_ready and dense.get(prompt_id, {}).get("hits"):
            hit_texts = [hit["text"] for hit in dense[prompt_id]["hits"]]
            jobs.append(("dense", [], hit_texts, [], None))
        elif dense_key not in found:
            status = "no_eligible_hits" if dense_ready else "blocked"
            store({"phase": "component", "key": dense_key, "condition": "dense", "prompt_id": prompt_id, "title": topic["title"], "status": status, "reason": None if dense_ready else retrieval.get("dense_identity")})
            found.add(dense_key)
        graph_row = graph.get(prompt_id) or {}
        graph_key = f"component:{prompt_id}:lightrag"
        if graph_ready and graph_row.get("status") != "failed" and graph_row.get("hits"):
            jobs.append(("lightrag", [], [hit["text"] for hit in graph_row["hits"]], [graph_row.get("relationship_block") or ""], None))
        elif graph_key not in found:
            reason = "blocked" if not graph_ready or graph_row.get("status") == "failed" else "no_eligible_hits"
            store({"phase": "component", "key": graph_key, "condition": "lightrag", "prompt_id": prompt_id, "title": topic["title"], "status": reason, "error": graph_row.get("error")})
            found.add(graph_key)
        for condition, headers, hits, trailers, evidence in jobs:
            key = f"component:{prompt_id}:{condition}"
            if not run_packed(
                model, tokenizer, found,
                phase="component", key=key, condition=condition, placement=placement,
                topic=topic, headers=headers, hits=hits, trailers=trailers, evidence_text=evidence,
            ):
                return False
        combined_key = f"combined:{prompt_id}"
        if not (dense_ready and graph_ready and graph_row.get("status") != "failed" and (dense.get(prompt_id, {}).get("hits") or graph_row.get("hits"))):
            if combined_key not in found:
                store({
                    "phase": "combined", "key": combined_key, "condition": "combined",
                    "prompt_id": prompt_id, "title": topic["title"], "status": "blocked",
                    "reason": "combined comparison requires eligible dense retrieval and LightRAG",
                })
                found.add(combined_key)
            continue
        dense_hits = list(dense.get(prompt_id, {}).get("hits") or [])
        graph_hits = list(graph_row.get("hits") or [])
        merged = []
        dropped = []
        for hit in dense_hits + graph_hits:
            duplicate = False
            for prior in merged:
                same_group = hit.get("group_id") and hit.get("group_id") == prior.get("group_id")
                overlap = longest_shared_word_span(hit.get("text") or "", prior.get("text") or "") >= 8
                if same_group or overlap:
                    duplicate = True
                    break
            if duplicate:
                dropped.append(hit.get("id"))
            else:
                merged.append(hit)
        key = f"combined:{prompt_id}"
        if key in found:
            continue
        if not run_packed(
            model, tokenizer, found,
            phase="combined", key=key, condition="combined", placement=placement, topic=topic,
            headers=[
                "PERSONA\n" + persona,
                "FORMAT\n" + format_text,
            ],
            hits=[hit["text"] for hit in merged],
            trailers=[graph_row.get("relationship_block") or ""],
            evidence_text="\n\n".join(hit["text"] for hit in merged),
        ):
            return False
        append_jsonl(EXP / "raw/combined_dedup.jsonl", {"prompt_id": prompt_id, "kept": len(merged), "dropped_ids": dropped})
    return True


def main() -> None:
    forensic_path = EXP / "raw/forensic.json"
    retrieval_path = EXP / "raw/retrieval.json"
    if not forensic_path.is_file() or not retrieval_path.is_file():
        raise SystemExit("forensic.json and retrieval.json must exist before generation")
    forensic = json.loads(forensic_path.read_text(encoding="utf-8"))
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    excerpt = forensic["excerpt_source"]["excerpt"]
    found = done_keys()
    reuse_title_only(found)
    model, tokenizer = load_model()
    try:
        if "identity:load" not in found:
            identity = {
                "phase": "identity", "key": "identity:load", "adapter_hash": EXPECTED_ADAPTER,
                "eos": model.generation_config.eos_token_id, "pad": PAD_ID,
                "min_new_tokens": model.generation_config.min_new_tokens,
                "unsloth_imported": "unsloth" in sys.modules,
                **resources(),
            }
            store(identity)
            found.add("identity:load")
        if not compatibility(model, tokenizer, found, excerpt):
            return
        decision = json.loads(DECISION.read_text(encoding="utf-8")) if DECISION.is_file() else choose_placement(excerpt)
        selected = decision.get("selected_placement")
        if not selected:
            store({"phase": "decision", "key": "decision:stop", "status": "no_functional_placement"})
            return
        component_and_combined(model, tokenizer, found, selected, retrieval)
    finally:
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
