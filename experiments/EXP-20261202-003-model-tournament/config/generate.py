"""Resumable generation. Loads one adapter at a time. Does not train."""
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
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def job_key(row: dict) -> tuple:
    return (
        row["name"], row["template"], row["key"], int(row["seed"]),
        float(row["temperature"]), float(row["top_p"]), float(row["repetition_penalty"]),
        row.get("ceiling"),
    )


def encode(tokenizer, instruction: str, template: str, device):
    messages = [{"role": "user", "content": instruction}]
    if template == "direct":
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        ids = ids.to(device)
    elif template == "closeout":
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    else:
        raise SystemExit(f"unknown template {template}")
    return ids


def main() -> None:
    if any("train_coverage" in arg for arg in sys.argv):
        raise SystemExit("train_coverage is not part of this run")
    stage = sys.argv[1] if len(sys.argv) > 1 else None
    jobs = []
    for line in (EXP / "config/jobs.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if stage is None or row["stage"] == stage:
            jobs.append(row)
    destination = EXP / "raw/generations.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(job_key(json.loads(line)))
    pending = [row for row in jobs if job_key(row) not in done]
    print(json.dumps({"pending": len(pending), "stage": stage}), flush=True)
    if not pending:
        return
    pending.sort(key=lambda row: (row["name"], row["template"], row["key"]))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    eos_ids = EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())
    loaded = None
    model = None
    hashes = {}
    for row in pending:
        identity = (row["name"], row["template"])
        if loaded != identity:
            if model is not None:
                base = model.unload()
                torch.cuda.empty_cache()
            adapter = ROOT / row["adapter"]
            model = PeftModel.from_pretrained(base, str(adapter))
            model.eval()
            loaded = identity
            hashes[row["name"]] = dir_hash(adapter)
            if row["name"] == "pass2" and hashes[row["name"]] != "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a":
                raise SystemExit("pass 2 hash changed")
            print(json.dumps({"loaded": row["name"], "template": row["template"], "hash": hashes[row["name"]]}), flush=True)
        ids = encode(tokenizer, row["instruction"], row["template"], model.device)
        prompt_len = int(ids.shape[1])
        ceiling = int(row["ceiling"]) if row.get("ceiling") else LIMIT - prompt_len
        if ceiling < 32:
            raise SystemExit(f"prompt leaves no room for {row['key']}")
        seed = int(row["seed"])
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                input_ids=ids, max_new_tokens=ceiling, do_sample=True,
                temperature=float(row["temperature"]), top_p=float(row["top_p"]),
                repetition_penalty=float(row["repetition_penalty"]),
                eos_token_id=[token for token in eos_ids if token is not None],
            )
        new_tokens = output[0, prompt_len:]
        token_ids = [int(token) for token in new_tokens.tolist()]
        hit = len(token_ids) >= ceiling
        reason = "ceiling" if hit else "eos" if token_ids and token_ids[-1] in eos_ids else "other"
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        record = dict(row)
        record.update({
            "adapter_hash": hashes[row["name"]],
            "base_model": PINNED,
            "base_revision": REVISION,
            "prompt_tokens": prompt_len,
            "prompt_prefix": [int(token) for token in ids[0, :8].tolist()],
            "output_budget": ceiling,
            "tokens": len(token_ids),
            "stop_reason": reason,
            "hit_ceiling": hit,
            "answer": answer,
            "seconds": round(time.perf_counter() - started, 3),
            "evaluator_planned": "completion-assessment.v2",
        })
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        print(json.dumps({
            "name": row["name"], "template": row["template"], "key": row["key"],
            "stop": reason, "tokens": len(token_ids), "seconds": record["seconds"],
        }), flush=True)
    if model is not None:
        model.unload()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
