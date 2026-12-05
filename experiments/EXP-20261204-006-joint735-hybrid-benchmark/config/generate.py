"""Generate the Joint735 Hybrid arm. Does not train and does not edit historical runs."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ADAPTER,
    ARM,
    BASE,
    BOS,
    CAPS,
    CONTRACT,
    EOS,
    EXP,
    EXPECTED_DIR_HASH,
    EXPECTED_WEIGHT_HASH,
    FORBIDDEN_STOP,
    REVISION,
    TOTAL_LIMIT,
    append_jsonl,
    benchmark_requests,
    build_messages,
    directory_hash,
    northwind_requests,
    record_runtime,
    sha256_file,
)


def stop_ollama() -> None:
    for name in ("llama3.1:latest", "llama3.1", "nomic-embed-text:latest", "nomic-embed-text"):
        subprocess.run(["ollama", "stop", name], check=False, capture_output=True)


def done_keys(path: Path) -> set[str]:
    found = set()
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("outcome") != "error":
            found.add(row.get("key"))
    return found


def assert_prompt(tokenizer, messages: list[dict]) -> tuple[list[int], int]:
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    )
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    prompt_ids = [int(token) for token in ids[0].tolist()]
    if not prompt_ids or prompt_ids[0] != BOS or prompt_ids.count(BOS) != 1:
        raise SystemExit("template is not the single-BOS direct path")
    return prompt_ids, int(ids.shape[1])


def generate_one(model, tokenizer, messages, cap: int, seed: int, eos_ids: list[int]) -> dict:
    prompt_ids, prompt_len = assert_prompt(tokenizer, messages)
    budget = min(cap, TOTAL_LIMIT - prompt_len)
    if budget < 32:
        return {
            "outcome": "error",
            "error": f"prompt uses {prompt_len} tokens and leaves under 32",
            "prompt_tokens": prompt_len,
            "new_tokens": 0,
            "text": "",
            "seconds": 0,
            "output_budget": budget,
            "sequence_limit_reduced_output": budget < cap,
            "bos_count": prompt_ids.count(BOS),
        }
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=torch.tensor([prompt_ids], device=model.device),
            max_new_tokens=budget,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - started
    new_ids = [int(token) for token in output[0][prompt_len:].tolist()]
    hit_ceiling = len(new_ids) >= budget
    stop_id = new_ids[-1] if new_ids else None
    stop = "eos" if stop_id in EOS else "length"
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    if not text:
        outcome = "empty"
    elif stop == "eos" and not hit_ceiling:
        outcome = "eos"
    else:
        outcome = "token_cap"
    return {
        "outcome": outcome,
        "text": text,
        "prompt_tokens": prompt_len,
        "new_tokens": len(new_ids),
        "output_budget": budget,
        "cap": cap,
        "sequence_limit_reduced_output": budget < cap,
        "bos_count": prompt_ids.count(BOS),
        "first_token": prompt_ids[0],
        "stop_token_id": stop_id,
        "stop_reason": stop,
        "hit_ceiling": hit_ceiling,
        "seconds": round(elapsed, 3),
        "tokens_per_second": round(len(new_ids) / elapsed, 3) if elapsed else None,
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 1048576, 1),
        "seed": seed,
    }


def run_panel(model, tokenizer, items: list[dict], cache: dict, out: Path, eos_ids: list[int]) -> None:
    finished = done_keys(out)
    pending = [item for item in items if item["key"] not in finished]
    print(json.dumps({"file": out.name, "pending": len(pending), "done": len(finished)}), flush=True)
    for index, item in enumerate(pending, start=1):
        slot = cache.get(item["key"]) if item["medium"] == "blog" else None
        messages, sections = build_messages(item, slot)
        result = generate_one(model, tokenizer, messages, CAPS[item["medium"]], int(item["seed"]), eos_ids)
        record = {
            "arm": ARM,
            "contract": CONTRACT,
            "key": item["key"],
            "medium": item["medium"],
            "panel": item["panel"],
            "prompt": item["prompt"],
            "seed": item["seed"],
            "sections": sections,
            "retrieval_seconds": None if slot is None else slot.get("retrieval_seconds"),
            "style_source": None if not slot else (slot.get("style") or {}).get("source_id"),
            "evidence_truncated": bool(slot and slot.get("evidence_truncated")),
            **result,
        }
        append_jsonl(out, record)
        print(json.dumps({
            "n": index,
            "of": len(pending),
            "key": item["key"],
            "outcome": result["outcome"],
            "tokens": result["new_tokens"],
            "seconds": result["seconds"],
        }), flush=True)


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    found = directory_hash(ADAPTER)
    weight = sha256_file(ADAPTER / "adapter_model.safetensors")
    if found != EXPECTED_DIR_HASH or weight != EXPECTED_WEIGHT_HASH:
        raise SystemExit(f"refusing to generate; dir {found[:16]} weight {weight[:16]}")
    identity = {
        "directory_hash": found,
        "weight_sha256": weight,
        "base": BASE,
        "revision": REVISION,
        "weights_modified": False,
    }
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "raw/checkpoint_identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    cache = json.loads((EXP / "raw/context_cache.json").read_text(encoding="utf-8"))["prompts"]
    jobs = []
    if stage in {"benchmark", "all"}:
        jobs.append((benchmark_requests(), EXP / "raw/generations.jsonl"))
    if stage in {"northwind", "all"}:
        jobs.append((northwind_requests(), EXP / "raw/generations_northwind.jsonl"))
    if not jobs:
        raise SystemExit("stage must be benchmark, northwind, or all")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=True)
    eos_ids = sorted(EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()))
    if FORBIDDEN_STOP in eos_ids:
        raise SystemExit("128008 is not an end id for this evaluation")
    for items, _path in jobs:
        for item in items:
            slot = cache.get(item["key"]) if item["medium"] == "blog" else None
            messages, _sections = build_messages(item, slot)
            assert_prompt(tokenizer, messages)
    stop_ollama()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        BASE,
        revision=REVISION,
        local_files_only=True,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER))
    model.eval()
    print(json.dumps({"loaded": found[:16], "gpu_mib": round(torch.cuda.memory_allocated() / 1048576, 1)}), flush=True)
    for items, path in jobs:
        run_panel(model, tokenizer, items, cache, path, eos_ids)
    record_runtime("generate_" + stage, time.perf_counter() - started, panel=stage)


if __name__ == "__main__":
    main()
