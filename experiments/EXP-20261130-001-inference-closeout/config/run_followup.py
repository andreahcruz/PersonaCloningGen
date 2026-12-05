"""Second-seed control check and a short left-padding comparison. Does not train."""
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
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
IDS = ["development:06", "development:08", "development:11", "development:22"]
OUT = EXP / "raw/runs.jsonl"


def resources() -> dict:
    torch.cuda.synchronize()
    used, total = [float(part) for part in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip().split(",")]
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "nvidia_used_mib": used, "nvidia_total_mib": total,
        "shared_mib": round(max(0.0, used - total), 1),
    }


def append(row: dict) -> None:
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    done = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            done.add((row.get("phase"), row.get("key")))
    topics = {}
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("prompt_id") in IDS:
            topics[row["prompt_id"]] = row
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
    instructions = [
        f"Write a blog post in the style of Jason Lemkin about: {topics[item]['title']}" for item in IDS
    ]
    started = time.perf_counter()
    prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        for text in instructions
    ]
    encoded = [tokenizer(prompt, return_tensors="pt", truncation=False) for prompt in prompts]
    tokenize_seconds = round(time.perf_counter() - started, 6)
    if ("profile", "tokenize") not in done:
        append({"phase": "profile", "key": "tokenize", "prompts": len(prompts), "seconds": tokenize_seconds})
    first = encoded[0]["input_ids"].to(model.device)
    mask = encoded[0]["attention_mask"].to(model.device)
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        model.generate(
            first, attention_mask=mask, max_new_tokens=1, do_sample=False,
            pad_token_id=tokenizer.eos_token_id, eos_token_id=model.generation_config.eos_token_id,
        )
    torch.cuda.synchronize()
    if ("profile", "ttft") not in done:
        append({"phase": "profile", "key": "ttft", "seconds": round(time.perf_counter() - started, 6), "prompt_tokens": int(first.shape[1])})
    for prompt_id, instruction, item in zip(IDS, instructions, encoded):
        key = f"{prompt_id}-second"
        if ("second_seed", key) in done:
            continue
        seed = int(topics[prompt_id]["seed"]) + 100003
        set_seed(seed)
        ids = item["input_ids"].to(model.device)
        attention = item["attention_mask"].to(model.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                ids, attention_mask=attention, max_new_tokens=4096, do_sample=True,
                temperature=0.7, top_p=0.9, repetition_penalty=1.15,
                pad_token_id=tokenizer.eos_token_id, eos_token_id=model.generation_config.eos_token_id,
            )
        elapsed = time.perf_counter() - started
        new_ids = output[0][ids.shape[1]:].tolist()
        eos = set(model.generation_config.eos_token_id)
        reason = "eos" if new_ids and new_ids[-1] in eos else ("length" if len(new_ids) >= 4096 else "other")
        append({
            "phase": "second_seed", "key": key, "prompt_id": prompt_id, "config": "A",
            "ceiling": 4096, "seed": seed, "title": topics[prompt_id]["title"],
            "instruction": instruction, "answer": tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            "prompt_tokens": int(ids.shape[1]), "generated_tokens": len(new_ids),
            "last_token_id": new_ids[-1] if new_ids else None, "stop_reason": reason,
            "seconds": round(elapsed, 3), **resources(),
        })
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    singles = []
    for index in (0, 1):
        ids = encoded[index]["input_ids"].to(model.device)
        attention = encoded[index]["attention_mask"].to(model.device)
        with torch.inference_mode():
            output = model.generate(
                ids, attention_mask=attention, max_new_tokens=128, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id,
            )
        singles.append(output[0][ids.shape[1]:].tolist())
    batch = tokenizer(prompts[:2], return_tensors="pt", padding=True, truncation=False)
    ids = batch["input_ids"].to(model.device)
    attention = batch["attention_mask"].to(model.device)
    with torch.inference_mode():
        output = model.generate(
            ids, attention_mask=attention, max_new_tokens=128, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id,
        )
    width = ids.shape[1]
    batched = [output[index][width:].tolist() for index in range(2)]
    match = [batched[index][:len(singles[index])] == singles[index] for index in range(2)]
    append({
        "phase": "left_pad_check", "key": "greedy-128", "match": match,
        "single_lengths": [len(item) for item in singles],
        "batch_lengths": [len(item) for item in batched],
        "padding_side": "left", "max_new_tokens": 128, "do_sample": False,
    })
    print(json.dumps({"tokenize_seconds": tokenize_seconds, "left_pad_match": match}))


if __name__ == "__main__":
    main()
