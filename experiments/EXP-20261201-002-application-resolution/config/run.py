"""Topic, context, and compact-assembly generations. Does not train."""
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

from assemble import dedupe, fit, words
from common import (
    ADAPTER,
    BASE,
    CAMPAIGN,
    DECODE,
    EOS_IDS,
    EXPECTED_ADAPTER,
    EXP,
    NEW_IDS,
    OLD_PANEL,
    PAD_ID,
    PERSONA_PATH,
    PREV_RETRIEVAL,
    RELIABLE_TOTAL,
    REVISION,
    dir_hash,
    load_development,
    read_jsonl,
    sha256_text,
)

OUT = EXP / "raw/runs.jsonl"
BLOG = "Write a blog post in the style of Jason Lemkin about: {title}"
X_TOPIC = "Write an X post in the style of Jason Lemkin about: {topic}"
LI_TOPIC = "Write a LinkedIn post in the style of Jason Lemkin about: {topic}"
X_MIN = "Write an X post in the style of Jason Lemkin.\nTopic: {topic}"
LI_MIN = "Write a LinkedIn post in the style of Jason Lemkin.\nTopic: {topic}"
X_LEN = (
    "Write an X post in the style of Jason Lemkin about: {topic}\n"
    "In the training posts, the median X post is about 21 words and about 130 characters. "
    "Most are a few sentences. Stop when the post is finished."
)
LI_LEN = (
    "Write a LinkedIn post in the style of Jason Lemkin about: {topic}\n"
    "In the training posts, the median LinkedIn post is about 130 words. "
    "Most are shorter than a blog and do not use a heading outline. Stop when the post is finished."
)


def nvidia() -> dict:
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip().split(",")]
    return {"nvidia_used_mib": used, "nvidia_total_mib": total, "shared_mib": max(0.0, used - total)}


def append(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def render(tokenizer, messages: list[dict]) -> tuple[str, list[int]]:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    return prompt, encoded["input_ids"][0].tolist()


def counter_for(tokenizer):
    def counter(messages: list[dict]) -> int:
        _, ids = render(tokenizer, messages)
        return len(ids)
    return counter


def load_model():
    if dir_hash(ADAPTER) != EXPECTED_ADAPTER:
        raise SystemExit("adapter hash mismatch")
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
    return model, tokenizer


def generate_one(model, tokenizer, ids: list[int], seed: int, ceiling: int, ban_eos: bool = False) -> dict:
    set_seed(seed)
    input_ids = torch.tensor([ids], device=model.device)
    attention = torch.ones_like(input_ids)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    kwargs = dict(
        input_ids=input_ids, attention_mask=attention, max_new_tokens=ceiling,
        pad_token_id=PAD_ID, eos_token_id=EOS_IDS,
    )
    if ban_eos:
        kwargs.update(do_sample=False, eos_token_id=[])
    else:
        kwargs.update(do_sample=True, **DECODE)
    with torch.inference_mode():
        output = model.generate(**kwargs)
    elapsed = time.perf_counter() - started
    new_ids = output[0, input_ids.shape[1]:].tolist()
    reason = "eos" if new_ids and new_ids[-1] in set(EOS_IDS) else ("length" if len(new_ids) >= ceiling else "other")
    usage = nvidia()
    return {
        "answer": tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
        "prompt_tokens": int(input_ids.shape[1]),
        "generated_tokens": len(new_ids),
        "stop_reason": reason,
        "seconds": round(elapsed, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        **usage,
    }


def ceiling_for(medium: str, title: str) -> int:
    if medium == "blog" and title.casefold().startswith("dear saastr"):
        return 2008
    return {"blog": 4096, "x": 256, "linkedin": 768}[medium]


def instruction_for(medium: str, topic: str, variant: str) -> str:
    table = {
        ("x", "topic"): X_TOPIC,
        ("linkedin", "topic"): LI_TOPIC,
        ("blog", "topic"): BLOG,
        ("x", "minimal"): X_MIN,
        ("linkedin", "minimal"): LI_MIN,
        ("x", "length"): X_LEN,
        ("linkedin", "length"): LI_LEN,
    }
    return table[(medium, variant)].format(topic=topic, title=topic)


def persona_slot(title: str) -> dict:
    import re
    from generate import load_persona

    profile = load_persona(PERSONA_PATH)
    title_words = {token.casefold() for token in re.findall(r"[A-Za-z]{4,}", title)}
    framing = profile.get("favorite_framing", {}).get("favorite_framing_phrases", [])
    picked = []
    for item in framing:
        tokens = {token.casefold() for token in re.findall(r"[A-Za-z]{4,}", str(item))}
        if tokens & title_words:
            picked.append(str(item))
        if len(picked) >= 2:
            break
    if len(picked) < 1:
        return {"name": "persona", "purpose": "perspective", "text": "", "provenance": "persona_profile", "drop_reason": "no_topic_overlap"}
    text = "Documented framing that overlaps the title. Perspective only, not a passage to continue.\n" + "\n".join(picked)
    return {"name": "persona", "purpose": "perspective", "text": words(text, 60), "provenance": "persona_profile"}


def format_slot(medium: str) -> dict:
    profiles = json.loads((CAMPAIGN / "MEDIUM_PROFILES.json").read_text(encoding="utf-8"))["profiles"]
    key = {"blog": "train_blog_conventional", "x": "train_x", "linkedin": "train_linkedin"}[medium]
    profile = profiles[key]
    text = (
        f"Empirical {medium} length, not a template: median about {profile['words_p50']} words. "
        "Stop at a natural ending. Do not add a heading outline."
    )
    return {"name": "format", "purpose": "medium_shape", "text": text, "provenance": key}


def retrieval_map() -> dict:
    merged = {}
    for path in (PREV_RETRIEVAL, EXP / "raw/retrieval_new.json"):
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        dense = (data.get("dense") or {}).get("topics") or {}
        graph = (data.get("lightrag") or {}).get("topics") or {}
        for prompt_id, item in dense.items():
            merged[prompt_id] = {
                "factual": item.get("factual") or [],
                "style": item.get("style") or {},
                "lightrag": (graph.get(prompt_id) or {}).get("relationship_block") or "",
            }
    return merged


def compact_slots(medium: str, title: str, payload: dict, user_text: str = "") -> list[dict]:
    slots = []
    if user_text:
        slots.append({
            "name": "user", "purpose": "user_supplied", "required": True,
            "text": "User-supplied information. Do not omit it, and do not treat it as a passage to continue.\n" + user_text,
            "provenance": "request",
        })
    facts = []
    provenance = []
    for item in (payload.get("factual") or [])[:2]:
        facts.append(words(item.get("text") or "", 40))
        provenance.append(item.get("id"))
    if facts:
        slots.append({
            "name": "dense", "purpose": "topical_evidence",
            "text": "Short train-owned excerpts. Use them only when they bear on the topic. Do not copy an 8-word span.\n" + "\n".join(facts),
            "provenance": provenance,
        })
    lines = [line for line in (payload.get("lightrag") or "").splitlines() if line.strip()][:4]
    if lines:
        slots.append({
            "name": "lightrag", "purpose": "relational_evidence",
            "text": "Relationship notes from train-owned sources. They are not a passage to continue.\n" + "\n".join(lines),
            "provenance": "lightrag_query_copy",
        })
    slots.append(persona_slot(title))
    examples = ((payload.get("style") or {}).get(medium) or [])[:1]
    if examples:
        slots.append({
            "name": "style", "purpose": "style_example",
            "text": "One same-medium style example. Do not continue it and do not copy its sentences.\n" + words(examples[0].get("text") or "", 35),
            "provenance": examples[0].get("id"),
        })
    slots.append(format_slot(medium))
    return dedupe(slots)


def boundary_probe(model, tokenizer) -> None:
    """One prefill near 3072 tokens and one forced 1536-token decode. Not a quality draft."""
    filler = " growth"
    piece = tokenizer(filler, add_special_tokens=False)["input_ids"]
    messages_seed = [{"role": "user", "content": "Write a blog post in the style of Jason Lemkin about: capacity boundary"}]
    prompt, ids = render(tokenizer, messages_seed)
    target = 3072
    while len(ids) < target:
        ids = ids[:-5] + piece + ids[-5:]
    ids = ids[:target]
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        model(torch.tensor([ids], device=model.device), use_cache=True, logits_to_keep=1)
    prefill_seconds = round(time.perf_counter() - started, 3)
    prefill_mem = nvidia()
    short = ids[:48]
    decoded = generate_one(model, tokenizer, short, 29863, 1536, ban_eos=True)
    report = {
        "prefill_tokens": len(ids),
        "prefill_seconds": prefill_seconds,
        "prefill_memory": prefill_mem,
        "prefill_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "forced_output": {key: decoded[key] for key in ("generated_tokens", "stop_reason", "seconds", "nvidia_used_mib", "shared_mib", "peak_allocated_mib", "prompt_tokens")},
        "note": "Hardware only. EOS was suppressed on the output probe. This is not a quality draft.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/boundary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"prefill_seconds": prefill_seconds, "forced_tokens": decoded["generated_tokens"], "nvidia": decoded["nvidia_used_mib"]}), flush=True)


def jobs(topics: dict) -> list[dict]:
    planned = []
    for prompt_id in OLD_PANEL:
        topic = topics[prompt_id]
        for medium in ("x", "linkedin"):
            for variant in ("minimal", "length"):
                planned.append({"phase": "topic", "medium": medium, "prompt_id": prompt_id, "condition": variant, "title": topic["title"], "seed": topic["seed"]})
    scenarios = context_scenarios()
    for scenario in scenarios:
        for medium in ("blog", "x", "linkedin"):
            for condition in ("none", "relevant_system", "distractor_system", "relevant_user"):
                planned.append({
                    "phase": "context", "medium": medium, "prompt_id": scenario["id"], "condition": condition,
                    "title": scenario["title"], "seed": scenario["seed"], "scenario": scenario,
                })
    for prompt_id in OLD_PANEL + NEW_IDS[:3]:
        topic = topics[prompt_id]
        for medium in ("blog", "linkedin"):
            planned.append({"phase": "compact", "medium": medium, "prompt_id": prompt_id, "condition": "compact", "title": topic["title"], "seed": topic["seed"]})
            if prompt_id in NEW_IDS[:3]:
                planned.append({"phase": "compact", "medium": medium, "prompt_id": prompt_id, "condition": "ft", "title": topic["title"], "seed": topic["seed"]})
    for prompt_id in NEW_IDS[3:]:
        topic = topics[prompt_id]
        for medium, condition in (
            ("blog", "ft"), ("blog", "compact"), ("x", "minimal_instruction"), ("x", "length_instruction"), ("linkedin", "ft"), ("linkedin", "compact"),
        ):
            phase = "confirm" if medium == "x" or condition == "ft" else "confirm"
            planned.append({"phase": "confirm", "medium": medium, "prompt_id": prompt_id, "condition": condition, "title": topic["title"], "seed": topic["seed"]})
            del phase
    for item in planned:
        item["key"] = f"{item['phase']}|{item['medium']}|{item['prompt_id']}|{item['condition']}"
    return planned


def context_scenarios() -> list[dict]:
    return [
        {
            "id": "northwind-hire",
            "seed": 2986401,
            "title": "Should Northwind Relay hire a VP of Sales before $1 million ARR?",
            "required": ["Northwind Relay", "14 customers", "$18,400", "March 2026"],
            "distractors": ["Blue Harbor", "250 employees"],
            "relevant": "Northwind Relay closed 14 customers in March 2026. Average ACV was $18,400. The board asked whether to hire a VP of Sales before $1 million ARR.",
            "distractor": "Blue Harbor Analytics has 250 employees. Its Paris office opens in June. The product will be renamed next week.",
        },
        {
            "id": "northwind-price",
            "seed": 2986402,
            "title": "Northwind Relay's board wants a 20% price increase.",
            "required": ["Northwind Relay", "0.4%", "20%"],
            "distractors": ["Tokyo office", "rename the product"],
            "relevant": "Northwind Relay's monthly logo churn is 0.4%. The board has asked for a 20% price increase this quarter.",
            "distractor": "Open a Tokyo office this summer and rename the product before the conference.",
        },
    ]


def build_messages(tokenizer, job: dict, payload: dict) -> dict:
    medium = job["medium"]
    title = job["title"]
    variant = {"minimal_instruction": "minimal", "length_instruction": "length"}.get(job["condition"])
    if job["condition"] in {"minimal", "length"} or (variant and job["phase"] == "confirm"):
        instruction = instruction_for(medium, title, variant or job["condition"])
        messages = [{"role": "user", "content": instruction}]
        return {"messages": messages, "instruction": instruction, "slots": [], "dropped": []}
    if job["phase"] == "topic":
        instruction = instruction_for(medium, title, job["condition"])
        messages = [{"role": "user", "content": instruction}]
        return {"messages": messages, "instruction": instruction, "slots": [], "dropped": []}
    if job["phase"] == "context":
        scenario = job["scenario"]
        instruction = instruction_for(medium, title, "topic") + " Use only company figures supplied with this request. If none were supplied, say the figures are missing and do not invent them."
        relevant = "User-supplied figures. They are not a passage to continue.\n" + scenario["relevant"]
        if job["condition"] == "none":
            messages = [{"role": "user", "content": instruction}]
        elif job["condition"] == "relevant_system":
            messages = [{"role": "system", "content": relevant}, {"role": "user", "content": instruction}]
        elif job["condition"] == "distractor_system":
            messages = [{"role": "system", "content": "Unrelated notes. They are not the user's figures.\n" + scenario["distractor"]}, {"role": "user", "content": instruction}]
        else:
            messages = [{"role": "user", "content": relevant + "\n\n" + instruction}]
        return {"messages": messages, "instruction": instruction, "slots": [{"name": job["condition"], "included": job["condition"] != "none"}], "dropped": []}
    instruction = instruction_for(medium, title, "topic")
    if job["condition"] == "ft":
        messages = [{"role": "user", "content": instruction}]
        return {"messages": messages, "instruction": instruction, "slots": [], "dropped": []}
    budget = 768 if medium == "blog" else 1536
    slots = compact_slots(medium, title, payload, "")
    packed = fit(slots, counter_for(tokenizer), budget, instruction)
    return {"messages": packed["messages"], "instruction": instruction, "slots": packed["slots"], "dropped": packed["dropped"]}


def main() -> None:
    topics = load_development(OLD_PANEL + NEW_IDS)
    found = {row.get("key") for row in read_jsonl(OUT)}
    planned = jobs(topics)
    retrieval = retrieval_map()
    model, tokenizer = load_model()
    if not (EXP / "metrics/boundary.json").is_file():
        boundary_probe(model, tokenizer)
    for job in planned:
        if job["key"] in found:
            continue
        payload = retrieval.get(job["prompt_id"]) or {}
        built = build_messages(tokenizer, job, payload)
        prompt, ids = render(tokenizer, built["messages"])
        ceiling = ceiling_for(job["medium"], job["title"])
        effective = max(32, min(ceiling, RELIABLE_TOTAL - len(ids)))
        result = generate_one(model, tokenizer, ids, int(job["seed"]), effective)
        if result["shared_mib"] > 0 or result["nvidia_used_mib"] >= 15800:
            append({"key": job["key"], "status": "memory_abort", "nvidia_used_mib": result["nvidia_used_mib"]})
            raise SystemExit(f"memory abort {job['key']}")
        row = {
            "phase": job["phase"],
            "key": job["key"],
            "medium": job["medium"],
            "prompt_id": job["prompt_id"],
            "condition": job["condition"],
            "title": job["title"],
            "seed": job["seed"],
            "instruction": built["instruction"],
            "instruction_sha256": sha256_text(built["instruction"]),
            "prompt": prompt,
            "prompt_sha256": sha256_text(prompt),
            "slots": built["slots"],
            "dropped_blocks": built["dropped"],
            "configured_ceiling": ceiling,
            "ceiling": effective,
            "required": (job.get("scenario") or {}).get("required"),
            "distractors": (job.get("scenario") or {}).get("distractors"),
            **DECODE,
            **result,
        }
        append(row)
        found.add(job["key"])
        print(f"stored {job['key']} tok={result['generated_tokens']} stop={result['stop_reason']} prompt={result['prompt_tokens']}", flush=True)
    print(json.dumps({"stored_keys": len(found)}), flush=True)


if __name__ == "__main__":
    main()
