"""Medium-aware drafts on multitask DPO pass 2. Does not train.

Resumable. Blog fine-tune-only rows are reused from the closeout when the
instruction, seed, and natural stop make the ceiling difference irrelevant.
"""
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
    CAMPAIGN,
    DECODE,
    EOS_IDS,
    EXP,
    EXPECTED_ADAPTER,
    PAD_ID,
    PERSONA_PATH,
    REVISION,
    SMOKE,
    application_instruction,
    dir_hash,
    historical_instruction,
    load_panel,
    sha256_text,
)
from host_finetune.train_only_index import format_factual_excerpts

CLOSEOUT = EXP.parents[1] / "experiments/EXP-20261130-001-inference-closeout/raw/runs.jsonl"
OUT = EXP / "raw/runs.jsonl"
CONDITIONS = ["A", "B", "C", "D", "E", "F", "G"]
TASK_NOTE = {
    "blog": (
        "Write one complete blog post on the user's title. Stop when the post is finished. "
        "Do not add a required heading outline, a forced list, or a thread."
    ),
    "x": (
        "Write one X post on the user's topic. Authentic posts are usually short. "
        "Do not write a blog, a numbered thread, or a LinkedIn essay. Stop when the post is finished."
    ),
    "linkedin": (
        "Write one LinkedIn post on the user's topic. Keep it shorter than a blog. "
        "Do not add a required heading outline or a forced list. Stop when the post is finished."
    ),
}


def nvidia() -> dict:
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip().split(",")]
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "nvidia_used_mib": used,
        "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_keys() -> set[str]:
    return {row.get("key") for row in read_jsonl(OUT)}


def contracts() -> dict:
    return json.loads((CAMPAIGN / "MEDIUM_GENERATION_CONTRACTS.json").read_text(encoding="utf-8"))


def ceiling_for(medium: str, title: str, table: dict) -> int:
    if medium == "blog" and title.casefold().startswith("dear saastr"):
        return int(table["dear_saastr"]["adopted_output_ceiling_tokens"])
    return int(table[medium]["adopted_output_ceiling_tokens"])


RELIABLE_TOTAL = 4096


def prompt_budget(medium: str) -> int:
    """Useful context budget inside the fast 4,096-token region."""
    if medium == "blog":
        return 768
    return 1536


def capped_new_tokens(ceiling: int, prompt_tokens: int) -> int:
    return max(32, min(ceiling, RELIABLE_TOTAL - prompt_tokens))


def persona_text(title: str) -> tuple[str, dict]:
    from generate import load_persona, summarize_persona

    profile = load_persona(PERSONA_PATH)
    import re
    words = {token.casefold() for token in re.findall(r"[A-Za-z]{4,}", title)}
    framing = profile.get("favorite_framing", {}).get("favorite_framing_phrases", [])
    themes = profile.get("favorite_themes", {}).get("top_content_words_and_bigrams", [])

    def hits(value: str) -> bool:
        tokens = {token.casefold() for token in re.findall(r"[A-Za-z]{4,}", str(value))}
        return bool(tokens & words)

    picked_framing = [item for item in framing if hits(item)][:8]
    picked_themes = [item for item in themes if hits(item)][:8]
    overlap = len(picked_framing) + len(picked_themes)
    if overlap < 2:
        text = (
            "Global persona profile. The stored profile has no topic slice that overlaps this title. "
            "This is perspective guidance, not a passage to continue.\n"
            + summarize_persona(profile)
        )
        return text, {"topic_overlap": overlap, "scope": "global"}
    text = "\n".join([
        "Topic-overlapping slices of the stored persona profile.",
        "This is perspective guidance, not a passage to continue.",
        "Framing: " + "; ".join(str(item) for item in picked_framing),
        "Themes: " + "; ".join(str(item) for item in picked_themes),
    ])
    return text, {"topic_overlap": overlap, "scope": "topic_slice"}


def format_text(medium: str) -> str:
    profiles = json.loads((CAMPAIGN / "MEDIUM_PROFILES.json").read_text(encoding="utf-8"))["profiles"]
    key = {"blog": "train_blog_conventional", "x": "train_x", "linkedin": "train_linkedin"}[medium]
    profile = profiles[key]
    return "\n".join([
        f"Descriptive profile of authentic train-owned {medium} posts. This is not a required template.",
        f"Typical length is about {profile['words_p50']} words, and the 90th percentile is about {profile['words_p90']} words.",
        f"Median nonempty lines: {profile['lines_p50']}. Share with a markdown heading: {profile['share_with_heading']}.",
        f"Share with a bullet or numbered line: {profile['share_with_bullet_or_list']}.",
        "Follow the shape only when it fits the post. Do not add a structure the request does not need.",
    ])


def dedupe_blocks(blocks: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[str]]:
    seen = set()
    kept = []
    dropped = []
    for name, text in blocks:
        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        fresh = []
        for paragraph in paragraphs:
            grams = tuple(paragraph.casefold().split()[:12])
            if len(grams) >= 8 and grams in seen:
                dropped.append(name)
                continue
            if len(grams) >= 8:
                seen.add(grams)
            fresh.append(paragraph)
        if fresh:
            kept.append((name, "\n\n".join(fresh)))
    return kept, dropped


def component_set(condition: str, medium: str) -> set[str]:
    if condition == "I":
        return {"B", "C", "D", "E", "F", "G"}
    if condition == "H":
        path = EXP / "metrics/h_selection.json"
        if not path.is_file():
            return set()
        selected = json.loads(path.read_text(encoding="utf-8")).get("by_medium") or {}
        return set(selected.get(medium) or [])
    if condition in {"B", "C", "D", "E", "F", "G"}:
        return {condition}
    return set()


def context_blocks(medium: str, title: str, condition: str, retrieval: dict) -> tuple[list, dict]:
    payload = retrieval
    selected = component_set(condition, medium)
    pieces = []
    meta = {"omitted": [], "components": sorted(selected)}
    if "B" in selected:
        pieces.append(("task", TASK_NOTE[medium]))
    if "C" in selected:
        pieces.append(("format", format_text(medium)))
    if "D" in selected:
        text, info = persona_text(title)
        pieces.append(("persona", text))
        meta["persona"] = info
    if "G" in selected:
        examples = ((payload.get("style") or {}).get(medium) or [])
        if examples:
            lines = [
                "Style examples from other train-owned posts in this medium.",
                "Do not continue them. Do not copy their sentences. Write a new post on the user's topic.",
            ]
            for index, example in enumerate(examples, 1):
                lines.append(f"[Style {index}]\n{example['text']}")
            pieces.append(("style", "\n".join(lines)))
        else:
            meta["omitted"].append("style_missing")
    if "E" in selected:
        facts = [item["text"] for item in (payload.get("factual") or []) if item.get("text")]
        if facts:
            pieces.append(("factual", format_factual_excerpts(facts)))
        else:
            meta["omitted"].append("factual_missing")
    if "F" in selected:
        block = (payload.get("lightrag") or "").strip()
        if block:
            pieces.append(("lightrag", "Relationship notes from train-owned sources. They are not a passage to continue.\n" + block))
        else:
            meta["omitted"].append("lightrag_missing")
    if condition in {"H", "I"}:
        pieces, dropped = dedupe_blocks(pieces)
        meta["deduped_paragraphs"] = dropped
    return pieces, meta


def render(tokenizer, messages: list[dict]) -> tuple[str, list[int]]:
    """Match the closeout call: render the chat text, then tokenize that string."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    return prompt, encoded["input_ids"][0].tolist()


def fit_context(tokenizer, medium: str, title: str, pieces: list[tuple[str, str]], budget: int) -> dict:
    instruction = application_instruction(medium, title)
    kept = list(pieces)
    dropped = []
    while True:
        context = "\n\n".join(text for _, text in kept).strip()
        messages = [{"role": "user", "content": instruction}] if not context else [
            {"role": "system", "content": context},
            {"role": "user", "content": instruction},
        ]
        prompt, ids = render(tokenizer, messages)
        if len(ids) <= budget or not kept:
            return {
                "messages": messages,
                "prompt": prompt,
                "ids": ids,
                "dropped_blocks": dropped,
                "within_budget": len(ids) <= budget,
                "instruction": instruction,
            }
        name, _ = kept.pop()
        dropped.append(name)


def load_model():
    if dir_hash(ADAPTER) != EXPECTED_ADAPTER:
        raise SystemExit("adapter hash mismatch")
    if "unsloth" in sys.modules:
        raise SystemExit("unsloth was imported")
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


def generate_one(model, tokenizer, ids: list[int], seed: int, ceiling: int, decoding: dict) -> dict:
    set_seed(seed)
    input_ids = torch.tensor([ids], device=model.device)
    attention = torch.ones_like(input_ids)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=ceiling,
            do_sample=True,
            temperature=decoding["temperature"],
            top_p=decoding["top_p"],
            repetition_penalty=decoding["repetition_penalty"],
            pad_token_id=PAD_ID,
            eos_token_id=EOS_IDS,
        )
    elapsed = time.perf_counter() - started
    new_ids = output[0, input_ids.shape[1]:].tolist()
    reason = "eos" if new_ids and new_ids[-1] in set(EOS_IDS) else ("length" if len(new_ids) >= ceiling else "other")
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    usage = nvidia()
    return {
        "answer": answer,
        "prompt_tokens": int(input_ids.shape[1]),
        "generated_tokens": len(new_ids),
        "last_token_id": new_ids[-1] if new_ids else None,
        "stop_reason": reason,
        "seconds": round(elapsed, 3),
        "tokens_per_second": round(len(new_ids) / elapsed, 3) if elapsed else None,
        **usage,
    }


def closeout_blog(prompt_id: str) -> dict | None:
    if not CLOSEOUT.is_file():
        return None
    for line in CLOSEOUT.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("phase") == "panel" and row.get("config") == "A" and row.get("prompt_id") == prompt_id:
            return row
    return None


def retrieval_for(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    dense = (data.get("dense") or {}).get("topics") or {}
    graph = (data.get("lightrag") or {}).get("topics") or {}
    merged = {}
    for prompt_id, topic in load_panel().items():
        item = dense.get(prompt_id) or {}
        merged[prompt_id] = {
            "factual": item.get("factual") or [],
            "style": item.get("style") or {},
            "lightrag": (graph.get(prompt_id) or {}).get("relationship_block") or "",
            "title": topic["title"],
        }
    return merged


def store_reused(topic: dict, ceiling: int, found: set[str], phase: str = "ablation") -> bool:
    key = f"{phase}|blog|{topic['prompt_id']}|A|A"
    if key in found:
        return True
    source = closeout_blog(topic["prompt_id"])
    if not source or int(source.get("seed") or -1) != int(topic["seed"]):
        return False
    if source.get("stop_reason") != "eos":
        return False
    if int(source.get("generated_tokens") or 10**9) > ceiling:
        return False
    instruction = application_instruction("blog", topic["title"])
    if source.get("instruction") != instruction:
        return False
    append({
        "phase": phase,
        "key": key,
        "medium": "blog",
        "prompt_id": topic["prompt_id"],
        "condition": "A",
        "decode": "A",
        "title": topic["title"],
        "seed": topic["seed"],
        "instruction": instruction,
        "instruction_sha256": sha256_text(instruction),
        "deviation": None,
        "reused_from": "EXP-20261130-001-inference-closeout panel A",
        "answer": source.get("answer"),
        "prompt_tokens": source.get("prompt_tokens"),
        "generated_tokens": source.get("generated_tokens"),
        "last_token_id": source.get("last_token_id"),
        "stop_reason": source.get("stop_reason"),
        "seconds": source.get("seconds"),
        "ceiling": ceiling,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
    })
    print(f"reused {key}", flush=True)
    return True


def jobs(table: dict) -> list[dict]:
    panel = load_panel()
    planned = []
    for medium, prompt_id in SMOKE:
        topic = panel[prompt_id]
        for name, decoding in DECODE.items():
            planned.append({
                "phase": "smoke", "medium": medium, "prompt_id": prompt_id, "condition": name,
                "decode": name, "decoding": decoding, "system": False,
            })
    for prompt_id, topic in panel.items():
        for medium in ("x", "linkedin"):
            planned.append({
                "phase": "historical", "medium": medium, "prompt_id": prompt_id, "condition": "historical",
                "decode": "A", "decoding": DECODE["A"], "system": False, "historical": True,
            })
        for medium in ("blog", "x", "linkedin"):
            for condition in CONDITIONS:
                planned.append({
                    "phase": "ablation", "medium": medium, "prompt_id": prompt_id, "condition": condition,
                    "decode": "A", "decoding": DECODE["A"], "system": condition != "A",
                })
            planned.append({
                "phase": "combo", "medium": medium, "prompt_id": prompt_id, "condition": "I",
                "decode": "A", "decoding": DECODE["A"], "system": True,
            })
            if (EXP / "metrics/h_selection.json").is_file():
                planned.append({
                    "phase": "combo", "medium": medium, "prompt_id": prompt_id, "condition": "H",
                    "decode": "A", "decoding": DECODE["A"], "system": True,
                })
    for item in planned:
        topic = panel[item["prompt_id"]]
        item["title"] = topic["title"]
        item["seed"] = topic["seed"]
        item["ceiling"] = ceiling_for(item["medium"], topic["title"], table)
        item["key"] = f"{item['phase']}|{item['medium']}|{item['prompt_id']}|{item['condition']}|{item['decode']}"
    return planned


def reuse_single_component_h(job: dict, found: set[str]) -> bool:
    """A one-component H is the ablation row already stored for that component."""
    if job.get("condition") != "H" or job["key"] in found:
        return False
    selected = component_set("H", job["medium"])
    if len(selected) != 1:
        return False
    source_key = f"ablation|{job['medium']}|{job['prompt_id']}|{next(iter(selected))}|A"
    source = next((row for row in read_jsonl(OUT) if row.get("key") == source_key and row.get("answer")), None)
    if source is None:
        return False
    copied = dict(source)
    copied.update({
        "phase": "combo",
        "key": job["key"],
        "condition": "H",
        "reused_from": source_key,
        "h_note": "H selected one component, so this is the matching ablation draft.",
    })
    append(copied)
    found.add(job["key"])
    print(f"reused {job['key']} from {source_key}", flush=True)
    return True


def run_job(model, tokenizer, job: dict, retrieval: dict, found: set[str]) -> None:
    if job["key"] in found:
        return
    if reuse_single_component_h(job, found):
        return
    if job["phase"] in {"ablation", "smoke"} and job["medium"] == "blog" and job["condition"] == "A" and job["decode"] == "A":
        if store_reused({"prompt_id": job["prompt_id"], "seed": job["seed"], "title": job["title"]}, job["ceiling"], found, phase=job["phase"]):
            found.add(job["key"])
            return
    payload = retrieval.get(job["prompt_id"]) or {}
    meta = {"omitted": []}
    if job.get("historical"):
        instruction = historical_instruction(job["medium"], job["title"])
        messages = [{"role": "user", "content": instruction}]
        prompt, ids = render(tokenizer, messages)
        packed = {"instruction": instruction, "prompt": prompt, "ids": ids, "dropped_blocks": [], "within_budget": True}
    elif job["condition"] == "A" or job["phase"] == "smoke":
        instruction = application_instruction(job["medium"], job["title"])
        messages = [{"role": "user", "content": instruction}]
        prompt, ids = render(tokenizer, messages)
        packed = {"instruction": instruction, "prompt": prompt, "ids": ids, "dropped_blocks": [], "within_budget": True}
    else:
        pieces, meta = context_blocks(job["medium"], job["title"], job["condition"], payload)
        budget = prompt_budget(job["medium"])
        packed = fit_context(tokenizer, job["medium"], job["title"], pieces, budget)
        meta["prompt_budget"] = budget
    effective_ceiling = capped_new_tokens(job["ceiling"], len(packed["ids"]))
    result = generate_one(model, tokenizer, packed["ids"], job["seed"], effective_ceiling, job["decoding"])
    if result["shared_mib"] > 0 or result["nvidia_used_mib"] >= 15800:
        append({"key": job["key"], "phase": job["phase"], "status": "memory_abort", **{k: result[k] for k in ("nvidia_used_mib", "shared_mib", "peak_allocated_mib")}})
        raise SystemExit(f"memory abort {job['key']} {result['nvidia_used_mib']}")
    evidence = ""
    for message in packed.get("messages") or []:
        if message.get("role") == "system":
            evidence = message.get("content") or ""
    deviation = None
    if job["medium"] in {"x", "linkedin"} and not job.get("historical"):
        deviation = "topic_conditioned_social_instruction"
    row = {
        "phase": job["phase"],
        "key": job["key"],
        "medium": job["medium"],
        "prompt_id": job["prompt_id"],
        "condition": job["condition"],
        "decode": job["decode"],
        "title": job["title"],
        "seed": job["seed"],
        "configured_ceiling": job["ceiling"],
        "ceiling": effective_ceiling,
        "temperature": job["decoding"]["temperature"],
        "top_p": job["decoding"]["top_p"],
        "repetition_penalty": job["decoding"]["repetition_penalty"],
        "instruction": packed["instruction"],
        "instruction_sha256": sha256_text(packed["instruction"]),
        "prompt": packed["prompt"],
        "prompt_sha256": sha256_text(packed["prompt"]),
        "components": meta.get("components") or [],
        "deviation": deviation,
        "dropped_blocks": packed["dropped_blocks"] + meta.get("omitted", []),
        "deduped_paragraphs": meta.get("deduped_paragraphs"),
        "persona": meta.get("persona"),
        "prompt_budget": meta.get("prompt_budget"),
        "within_budget": packed["within_budget"],
        "evidence_text": evidence,
        "reused_from": None,
        **result,
    }
    append(row)
    found.add(job["key"])
    print(f"stored {job['key']} tokens={result['generated_tokens']} stop={result['stop_reason']} prompt={result['prompt_tokens']}", flush=True)


def main() -> None:
    table = contracts()
    found = done_keys()
    planned = jobs(table)
    retrieval = retrieval_for(EXP / "raw/retrieval.json")
    model, tokenizer = load_model()
    for job in planned:
        run_job(model, tokenizer, job, retrieval, found)
    print(json.dumps({"stored_keys": len(done_keys())}))


if __name__ == "__main__":
    main()
