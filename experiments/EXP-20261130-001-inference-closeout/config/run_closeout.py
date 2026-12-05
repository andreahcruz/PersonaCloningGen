"""Bounded inference closeout for multitask DPO pass 2. Does not train."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ADAPTER = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
SUBSET = [
    "development:00", "development:01", "development:04", "development:06",
    "development:07", "development:08", "development:09", "development:10",
    "development:11", "development:13", "development:22", "development:23",
]
PREFIX_IDS = ["development:06", "development:08"]
SMOKE_IDS = ["development:00", "development:04", "development:06", "development:08"]
SECOND_SEED_IDS = ["development:06", "development:08", "development:11", "development:22"]
CONFIGS = {
    "A": (0.7, 0.9, 1.15),
    "B": (0.5, 0.9, 1.15),
    "C": (0.9, 0.9, 1.15),
    "D": (0.7, 0.9, 1.05),
    "E": (0.7, 0.9, 1.00),
}
FORMAT_NOTE = (
    "Format guidance: write one blog post of roughly 700 to 1,200 words, "
    "with a short opening, a few concrete points, and a closing line."
)
OUT = EXP / "raw/runs.jsonl"
METRICS = EXP / "metrics"


def dir_hash(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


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


def append(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_keys() -> set[tuple]:
    if not OUT.exists():
        return set()
    keys = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        keys.add((row.get("phase"), row.get("key")))
    return keys


def topics() -> dict[str, dict]:
    rows = {}
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("stage") == "development" and row["prompt_id"] in SUBSET:
            rows[row["prompt_id"]] = row
    if set(rows) != set(SUBSET):
        raise SystemExit("diagnostic subset is missing from the development topic file")
    return rows


def prompt_for(title: str, kind: str, persona: str, excerpt: str) -> str:
    base = f"Write a blog post in the style of Jason Lemkin about: {title}"
    if kind == "A":
        return base
    if kind == "B":
        return base + "\n\n" + FORMAT_NOTE
    if kind == "C":
        return base + "\n\nStructured persona profile:\n" + persona
    if kind == "D":
        from host_finetune.train_only_index import format_factual_excerpts
        return base + "\n\n" + format_factual_excerpts([excerpt])
    raise SystemExit(kind)


def generate(model, tokenizer, instruction: str, seed: int, max_new: int, temperature: float, top_p: float, penalty: float) -> dict:
    set_seed(seed)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded["attention_mask"].to(model.device)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=max_new,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=penalty,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=model.generation_config.eos_token_id,
        )
    elapsed = time.perf_counter() - started
    new_ids = output[0][input_ids.shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos_set = {eos} if isinstance(eos, int) else set(eos)
    reason = "eos" if new_ids and new_ids[-1] in eos_set else ("length" if len(new_ids) >= max_new else "other")
    answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    usage = resources()
    if usage["shared_mib"] > 0 or usage["nvidia_used_mib"] >= 16000:
        raise SystemExit(f"memory abort {usage}")
    return {
        "answer": answer,
        "prompt_tokens": int(input_ids.shape[1]),
        "generated_tokens": len(new_ids),
        "last_token_id": new_ids[-1] if new_ids else None,
        "stop_reason": reason,
        "seconds": round(elapsed, 3),
        "tokens_per_second": round(len(new_ids) / elapsed, 3) if elapsed else None,
        "new_ids": new_ids,
        **usage,
    }


def main() -> None:
    if dir_hash(ADAPTER) != EXPECTED:
        raise SystemExit("adapter hash mismatch")
    found = done_keys()
    METRICS.mkdir(parents=True, exist_ok=True)
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()
    load_seconds = round(time.perf_counter() - load_started, 3)
    chosen = topics()
    from generate import load_persona, summarize_persona
    persona = summarize_persona(load_persona(ROOT / "data/persona_profile.json"))
    from host_finetune.voice_distance import load_reference_texts
    blogs = load_reference_texts(40)["blog"]
    excerpt = " ".join(blogs[0].split()[:120])
    identity = {
        "phase": "identity",
        "key": "load",
        "adapter_hash": EXPECTED,
        "base": BASE,
        "revision": REVISION,
        "load_seconds": load_seconds,
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "eos_token_id": tokenizer.eos_token_id,
        "generation_eos": model.generation_config.eos_token_id,
        "generation_max_length": model.generation_config.max_length,
        "unsloth_imported": "unsloth" in sys.modules,
        **resources(),
    }
    if ("identity", "load") not in found:
        append(identity)
    ceilings = [2008, 4096, 8192, 16384]
    capacity = []
    token = tokenizer.encode("The company grew.", add_special_tokens=False)[:1] or [tokenizer.eos_token_id]
    for ceiling in ceilings:
        key = f"prefill-{ceiling}"
        if ("capacity", key) in found:
            continue
        try:
            ids = torch.tensor([token * ceiling], device=model.device)
            mask = torch.ones_like(ids)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    ids, attention_mask=mask, max_new_tokens=32, do_sample=False,
                    pad_token_id=tokenizer.eos_token_id, eos_token_id=model.generation_config.eos_token_id,
                )
            elapsed = time.perf_counter() - started
            row = {
                "phase": "capacity", "key": key, "ceiling": ceiling, "prefill_tokens": ceiling,
                "generated_tokens": int(output.shape[1] - ceiling), "seconds": round(elapsed, 3),
                "status": "ok", **resources(),
            }
        except RuntimeError as exc:
            row = {"phase": "capacity", "key": key, "ceiling": ceiling, "status": "failed", "error": str(exc)[:500]}
        append(row)
        capacity.append(row)
        if row["status"] != "ok":
            break
        torch.cuda.empty_cache()
    saved = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    capacity = [row for row in saved if row.get("phase") == "capacity"]
    usable = [row["ceiling"] for row in capacity if row.get("status") == "ok" and row.get("nvidia_used_mib", 99999) < 14500]
    operational = max(usable) if usable else 2008
    (METRICS / "capacity_choice.json").write_text(json.dumps({
        "operational_output_ceiling": operational,
        "rows": capacity,
        "rule": "largest successful prefill-plus-32 whose nvidia used memory stayed under 14500 MiB",
    }, indent=2), encoding="utf-8")
    prefix_ok = True
    for prompt_id in PREFIX_IDS:
        topic = chosen[prompt_id]
        instruction = prompt_for(topic["title"], "A", persona, excerpt)
        sequences = {}
        for ceiling in (2008, operational):
            key = f"{prompt_id}-{ceiling}"
            if ("prefix", key) not in found:
                result = generate(model, tokenizer, instruction, int(topic["seed"]), ceiling, 0.7, 0.9, 1.15)
                stored = dict(result)
                sequences[ceiling] = stored.pop("new_ids")
                append({"phase": "prefix", "key": key, "prompt_id": prompt_id, "ceiling": ceiling, **stored})
            else:
                sequences[ceiling] = None
        if sequences.get(2008) is not None and sequences.get(operational) is not None:
            short = sequences[2008]
            long = sequences[operational]
            match = long[:len(short)] == short
            prefix_ok = prefix_ok and match
            append({"phase": "prefix_compare", "key": prompt_id, "match": match, "short": len(short), "long": len(long)})
    panel_ceiling = operational
    for prompt_id in SUBSET:
        topic = chosen[prompt_id]
        instruction = prompt_for(topic["title"], "A", persona, excerpt)
        key = f"{prompt_id}-A-{panel_ceiling}"
        if ("panel", key) in found:
            continue
        result = generate(model, tokenizer, instruction, int(topic["seed"]), panel_ceiling, 0.7, 0.9, 1.15)
        result.pop("new_ids")
        append({
            "phase": "panel", "key": key, "prompt_id": prompt_id, "config": "A",
            "ceiling": panel_ceiling, "seed": int(topic["seed"]), "title": topic["title"],
            "instruction": instruction, **result,
        })
    for name, (temperature, top_p, penalty) in CONFIGS.items():
        if name == "A":
            continue
        for prompt_id in SUBSET:
            topic = chosen[prompt_id]
            instruction = prompt_for(topic["title"], "A", persona, excerpt)
            key = f"{prompt_id}-{name}-{panel_ceiling}"
            if ("decode", key) in found:
                continue
            result = generate(model, tokenizer, instruction, int(topic["seed"]), panel_ceiling, temperature, top_p, penalty)
            result.pop("new_ids")
            append({
                "phase": "decode", "key": key, "prompt_id": prompt_id, "config": name,
                "ceiling": panel_ceiling, "seed": int(topic["seed"]), "temperature": temperature,
                "top_p": top_p, "repetition_penalty": penalty, "title": topic["title"],
                "instruction": instruction, **result,
            })
    for prompt_id in SMOKE_IDS:
        topic = chosen[prompt_id]
        for kind in ("A", "B", "C", "D"):
            key = f"{prompt_id}-{kind}"
            if ("smoke", key) in found:
                continue
            instruction = prompt_for(topic["title"], kind, persona, excerpt)
            result = generate(model, tokenizer, instruction, int(topic["seed"]), panel_ceiling, 0.7, 0.9, 1.15)
            result.pop("new_ids")
            append({
                "phase": "smoke", "key": key, "prompt_id": prompt_id, "kind": kind,
                "ceiling": panel_ceiling, "seed": int(topic["seed"]), "title": topic["title"],
                "instruction": instruction, "prompt_tokens_check": result["prompt_tokens"], **result,
            })
    batch_ids = ["development:06", "development:07", "development:00", "development:09"]
    batch_prompts = [prompt_for(chosen[item]["title"], "A", persona, excerpt) for item in batch_ids]
    encoded = []
    for instruction in batch_prompts:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
        )
        encoded.append(tokenizer(prompt, return_tensors="pt", truncation=False)["input_ids"][0])
    for batch_size in (1, 2, 4, 8):
        key = f"batch-{batch_size}"
        if ("throughput", key) in found:
            continue
        group = [encoded[index % len(encoded)] for index in range(batch_size)]
        width = max(int(item.shape[0]) for item in group)
        ids = torch.full((batch_size, width), tokenizer.eos_token_id, dtype=torch.long, device=model.device)
        mask = torch.zeros((batch_size, width), dtype=torch.long, device=model.device)
        for index, item in enumerate(group):
            ids[index, : item.shape[0]] = item.to(model.device)
            mask[index, : item.shape[0]] = 1
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                output = model.generate(
                    ids, attention_mask=mask, max_new_tokens=panel_ceiling, do_sample=False,
                    pad_token_id=tokenizer.eos_token_id, eos_token_id=model.generation_config.eos_token_id,
                )
            elapsed = time.perf_counter() - started
            eos = model.generation_config.eos_token_id
            eos_set = {eos} if isinstance(eos, int) else set(eos)
            new_counts = []
            for index in range(batch_size):
                generated = output[index, width:].tolist()
                count = len(generated)
                for position, token in enumerate(generated, 1):
                    if token in eos_set:
                        count = position
                        break
                new_counts.append(count)
            row = {
                "phase": "throughput", "key": key, "batch_size": batch_size, "status": "ok",
                "seconds": round(elapsed, 3), "new_token_counts": new_counts,
                "aggregate_tokens_per_second": round(sum(new_counts) / elapsed, 3) if elapsed else None,
                "max_new_tokens": panel_ceiling, "do_sample": False, **resources(),
            }
        except RuntimeError as exc:
            row = {"phase": "throughput", "key": key, "batch_size": batch_size, "status": "failed", "error": str(exc)[:500]}
        append(row)
        if row["status"] != "ok":
            break
    (METRICS / "prefix_ok.json").write_text(json.dumps({"prefix_match_recorded": prefix_ok}, indent=2), encoding="utf-8")
    print(json.dumps({"operational": operational, "load_seconds": load_seconds, "prefix_ok_this_process": prefix_ok}))


if __name__ == "__main__":
    main()
