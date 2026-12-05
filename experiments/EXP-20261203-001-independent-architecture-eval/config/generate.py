"""Resumable independent generation. One adapter load per process. Does not train."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import CHAR_LIMITS, EVALUATOR_VERSION, assess
from host_finetune.medium_guidance import assemble
from host_finetune.voice_distance import style_distance

PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
DPO = ROOT / "experiments/EXP-20261202-002-interleaved-sft/raw/dpo/step_0735"
EXPECTED = {
    "pass2": "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a",
    "dpo735": "f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43",
}
PROFILES = json.loads(
    (ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json").read_text(encoding="utf-8")
)
STYLE = {
    "blog": PROFILES["train_blog_excluding_panel"]["style"],
    "x": PROFILES["train_x"]["style"],
    "linkedin": PROFILES["train_linkedin"]["style"],
}
PERSONA = json.loads(
    (ROOT / "experiments/EXP-20261202-003-model-tournament/config/persona_profile_mapped.json").read_text(encoding="utf-8")
)
STYLES = json.loads((ROOT / "experiments/EXP-20261201-007-writing-selection/raw/style_examples.json").read_text(encoding="utf-8"))
LEDGER = EXP / "raw/generations.jsonl"
MISSING = EXP / "raw/missing.jsonl"


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def persona_block() -> str:
    topics = ", ".join(PERSONA.get("core_topics") or [])
    words = " ".join((PERSONA.get("style") or {}).get("characteristic_words") or [])
    return (
        "Persona profile for Jason Lemkin. Use it as voice context, not as a request to quote it.\n"
        f"Core topics: {topics}\nCharacteristic vocabulary: {words}"
    )


def routed(medium: str) -> str:
    return "pass2" if medium == "blog" else "dpo735"


def arms_for(adapter: str, medium: str, subset: bool) -> list[str]:
    arms = []
    if adapter == "base":
        arms.append("A")
        if subset:
            arms.extend(["F", "G", "H", "I"])
    elif adapter == "pass2":
        arms.append("B")
        if subset:
            arms.append("D")
            if routed(medium) == "pass2":
                arms.extend(["J", "K", "L"])
    elif adapter == "dpo735":
        arms.append("C")
        if subset:
            arms.append("E")
            if routed(medium) == "dpo735":
                arms.extend(["J", "K", "L"])
    return arms


def system_blocks(arm: str, medium: str, bundle: dict) -> tuple[list[tuple[str, str]], list[str]]:
    dense = (bundle.get("dense") or {}).get("text")
    graph = (bundle.get("lightrag") or {}).get("text")
    persona = (bundle.get("personarag") or {}).get("text")
    guidance = assemble(medium)
    style = (STYLES.get(medium) or {}).get("text")
    omitted = []
    blocks: list[tuple[str, str]] = []
    if arm in {"F", "K"}:
        blocks.append(("persona_profile", persona_block()))
    if arm == "K":
        if guidance:
            blocks.append(("medium_guidance", guidance))
        else:
            omitted.append("medium_guidance")
    if arm in {"D", "E", "G"}:
        if dense:
            blocks.append(("dense", "Train-only retrieved note. Use it as evidence, not as wording to copy.\n\n" + dense))
        else:
            omitted.append("dense")
    if arm == "H" or arm == "J":
        if graph:
            blocks.append(("lightrag", "Stored catalog note from a different source. This is not a live ontology.\n\n" + graph))
        else:
            omitted.append("lightrag")
    if arm == "I":
        if persona:
            blocks.append(("personarag", "Train-only note selected by query rewrite and vocabulary reranking. This is not the full PersonaRAG agent loop.\n\n" + persona))
        else:
            omitted.append("personarag")
    if arm == "L":
        if guidance:
            blocks.append(("medium_guidance", guidance))
        else:
            omitted.append("medium_guidance")
        if style:
            blocks.append(("style_example", "Style example from a different post. Do not copy it.\n\n" + style))
        else:
            omitted.append("style_example")
        if dense:
            blocks.append(("dense", "Train-only retrieved note.\n\n" + dense))
        else:
            omitted.append("dense")
        if graph:
            blocks.append(("lightrag", "Stored catalog note.\n\n" + graph))
        else:
            omitted.append("lightrag")
    return blocks, omitted


def done_keys() -> set[tuple]:
    found = set()
    if not LEDGER.is_file():
        return found
    with LEDGER.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            found.add((row.get("adapter"), row.get("arm"), row.get("key")))
    return found


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    adapter = sys.argv[1]
    phase = sys.argv[2] if len(sys.argv) > 2 else "all"
    if adapter not in {"base", "pass2", "dpo735"}:
        raise SystemExit("adapter must be base, pass2, or dpo735")
    if adapter != "base" and dir_hash({"pass2": PASS2, "dpo735": DPO}[adapter]) != EXPECTED[adapter]:
        raise SystemExit(f"{adapter} hash changed")
    sample = json.loads((EXP / "INDEPENDENT_SAMPLE_MANIFEST.json").read_text(encoding="utf-8"))
    context_path = EXP / "metrics/frozen_context.json"
    if not context_path.is_file():
        raise SystemExit("frozen context is not written yet")
    context = json.loads(context_path.read_text(encoding="utf-8")).get("requests") or {}
    requests = sorted(sample["requests"], key=lambda row: ({"x": 0, "linkedin": 1, "blog": 2}[row["medium"]], row["seed"]))
    pending = []
    finished = done_keys()
    for item in requests:
        bundle = context.get(item["key"]) or {}
        for arm in arms_for(adapter, item["medium"], bool(item.get("architecture_subset"))):
            if (adapter, arm, item["key"]) in finished:
                continue
            if phase == "p1" and arm not in {"A", "B", "C", "D", "E"}:
                continue
            if phase == "rest" and arm in {"A", "B", "C", "D", "E"}:
                continue
            blocks, omitted = system_blocks(arm, item["medium"], bundle)
            if omitted:
                append(MISSING, {
                    "adapter": adapter, "arm": arm, "key": item["key"], "medium": item["medium"],
                    "reason": "required context missing", "omitted": omitted,
                })
                continue
            pending.append((item, arm, blocks))
    print(json.dumps({"adapter": adapter, "pending": len(pending)}), flush=True)
    if not pending:
        return
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = base if adapter == "base" else PeftModel.from_pretrained(base, str({"pass2": PASS2, "dpo735": DPO}[adapter]))
    model.eval()
    eos_ids = sorted(EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()))
    if 128008 in eos_ids:
        raise SystemExit("128008 is not an end id for this evaluation")
    model_hash = "base:" + REVISION if adapter == "base" else EXPECTED[adapter]
    for index, (item, arm, blocks) in enumerate(pending, start=1):
        messages = []
        if blocks:
            messages.append({"role": "system", "content": "\n\n".join(text for _label, text in blocks)})
        messages.append({"role": "user", "content": item["prompt"]})
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        prompt_ids = [int(token) for token in ids[0].tolist()]
        if prompt_ids[0] != 128000 or prompt_ids.count(128000) != 1:
            raise SystemExit("template is not the single-BOS direct path")
        prompt_len = int(ids.shape[1])
        budget = LIMIT - prompt_len
        if budget < 32:
            append(MISSING, {"adapter": adapter, "arm": arm, "key": item["key"], "reason": "prompt leaves fewer than 32 output tokens", "prompt_tokens": prompt_len})
            continue
        random.seed(item["seed"])
        torch.manual_seed(item["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(item["seed"])
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                input_ids=ids.to(model.device),
                max_new_tokens=budget,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = round(time.perf_counter() - started, 3)
        new_ids = [int(token) for token in output[0][prompt_len:].tolist()]
        hit_ceiling = len(new_ids) >= budget
        stop = "eos" if new_ids and new_ids[-1] in EOS else "length"
        answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        scored = assess(item["medium"], answer, stop_reason=stop, hit_ceiling=hit_ceiling)
        limit = CHAR_LIMITS.get(item["medium"])
        distance = style_distance(answer, STYLE[item["medium"]])
        record = {
            "adapter": adapter,
            "model_hash": model_hash,
            "arm": arm,
            "key": item["key"],
            "medium": item["medium"],
            "seed": item["seed"],
            "prompt": item["prompt"],
            "answer": answer,
            "components": [label for label, _text in blocks],
            "context_ids": {
                "dense": (context.get(item["key"]) or {}).get("dense", {}) and (context.get(item["key"]) or {}).get("dense", {}).get("id"),
                "lightrag": ((context.get(item["key"]) or {}).get("lightrag") or {}).get("id") if arm in {"H", "J", "L"} else None,
                "personarag": ((context.get(item["key"]) or {}).get("personarag") or {}).get("id") if arm == "I" else None,
            },
            "prompt_tokens": prompt_len,
            "output_budget": budget,
            "tokens": len(new_ids),
            "stop_reason": stop,
            "hit_ceiling": hit_ceiling,
            "natural_eos": stop == "eos" and not hit_ceiling,
            "finished": scored["finished"],
            "characters": scored["characters"],
            "words": scored["words"],
            "platform_ok": True if limit is None else scored["characters"] <= limit,
            "style_distance": None if distance is None else round(distance, 4),
            "seconds": elapsed,
            "evaluator": EVALUATOR_VERSION,
            "decoding": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15, "limit": LIMIT},
            "topic_code": None,
            "coherence": None,
            "perspective": None,
        }
        append(LEDGER, record)
        print(f"{index}/{len(pending)} {arm} {item['key']} tokens={len(new_ids)} finished={scored['finished']} {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
