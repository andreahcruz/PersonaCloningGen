"""Generate checkpoint-250 drafts that the preference pilot does not already have.

Reuses a prior generation only when the prompt, seed, budget, and adapter hash
match. Does not train and does not edit source articles.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from host_finetune.generation_diagnostics import stop_metadata

OUT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
ADAPTER_SHA = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
SELECTION = OUT / "raw" / "selection.json"
GENERATIONS = OUT / "raw" / "generations.jsonl"
REUSE = OUT / "raw" / "reused_generations.jsonl"

SEED = 42
MAX_SEQ = 4096
MAX_NEW_TOKENS = 2008
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.15


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reusable(row: dict, prompts: dict[str, dict]) -> bool:
    item = prompts.get(row.get("prompt") or "")
    if item is None or not (row.get("answer") or "").strip():
        return False
    if row.get("seed") != SEED:
        return False
    if row.get("max_new_tokens") != MAX_NEW_TOKENS:
        return False
    if row.get("adapter_sha256") != ADAPTER_SHA:
        return False
    if row.get("retrieval") not in (None, False):
        return False
    source = row.get("source_document_id")
    if source and source != item["source_document_id"]:
        return False
    if row.get("arm") not in (None, "contract"):
        return False
    return True


def search_existing(prompts: dict[str, dict]) -> dict[str, dict]:
    found = {}
    for path in (ROOT / "experiments").rglob("*generation*.jsonl"):
        if "EXP-20261115-008" in path.parts:
            continue
        if path.stat().st_size > 80_000_000:
            continue
        try:
            for row in read_jsonl(path):
                if not isinstance(row, dict) or not reusable(row, prompts):
                    continue
                prompt = row["prompt"]
                if prompt in found:
                    continue
                found[prompt] = {
                    "prompt": prompt,
                    "answer": row["answer"],
                    "reused_from": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "reused_id": row.get("id"),
                    "seed": row.get("seed", SEED),
                    "adapter_sha256": row.get("adapter_sha256", ADAPTER_SHA),
                }
        except (json.JSONDecodeError, UnicodeError, OSError):
            continue
    return found


def main() -> None:
    selected = json.loads(SELECTION.read_text(encoding="utf-8"))["items"]
    prompts = {row["prompt"]: row for row in selected}
    existing = {}
    for row in read_jsonl(GENERATIONS):
        existing[row["prompt"]] = row
    reused = search_existing(prompts)
    REUSE.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reused.values()),
        encoding="utf-8",
    )
    pending = [row for row in selected if row["prompt"] not in existing and row["prompt"] not in reused]
    print(f"selected {len(selected)} reused {len(reused)} already_written {len(existing)} pending {len(pending)}", flush=True)
    if reused:
        with GENERATIONS.open("a", encoding="utf-8") as handle:
            for item in selected:
                prior = reused.get(item["prompt"])
                if prior is None or item["prompt"] in existing:
                    continue
                record = {
                    "pair_id": item["pair_id"],
                    "source_document_id": item["source_document_id"],
                    "group_id": item["group_id"],
                    "prompt": item["prompt"],
                    "answer": prior["answer"],
                    "reused_from": prior["reused_from"],
                    "seed": SEED,
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "repetition_penalty": REPETITION_PENALTY,
                    "do_sample": True,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "max_seq_length": MAX_SEQ,
                    "retrieval": False,
                    "adapter_sha256": ADAPTER_SHA,
                    "base_model": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
                    "generated_this_run": False,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                existing[item["prompt"]] = record
    if not pending:
        return

    digest = sha256_file(ADAPTER / "adapter_model.safetensors")
    if digest != ADAPTER_SHA:
        raise SystemExit(f"adapter hash mismatch: {digest}")
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(ADAPTER),
        max_seq_length=MAX_SEQ,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    GENERATIONS.parent.mkdir(parents=True, exist_ok=True)
    with GENERATIONS.open("a", encoding="utf-8") as handle:
        for item in pending:
            set_seed(SEED)
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            prompt_tokens = int(encoded["input_ids"].shape[1])
            if prompt_tokens + MAX_NEW_TOKENS > MAX_SEQ:
                raise SystemExit(f"{item['pair_id']} exceeds {MAX_SEQ}")
            input_ids = encoded["input_ids"].to(model.device)
            attention = encoded.get("attention_mask")
            if attention is not None:
                attention = attention.to(model.device)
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
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated_ids = output[0][input_ids.shape[1]:].tolist()
            answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            stopping = stop_metadata(generated_ids, model.generation_config.eos_token_id, MAX_NEW_TOKENS)
            record = {
                "pair_id": item["pair_id"],
                "source_document_id": item["source_document_id"],
                "group_id": item["group_id"],
                "prompt": item["prompt"],
                "answer": answer,
                "seed": SEED,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "repetition_penalty": REPETITION_PENALTY,
                "do_sample": True,
                "max_new_tokens": MAX_NEW_TOKENS,
                "max_seq_length": MAX_SEQ,
                "prompt_tokens": prompt_tokens,
                "retrieval": False,
                "adapter_sha256": digest,
                "base_model": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
                "generated_this_run": True,
                "reused_from": None,
                "latency_seconds": round(time.perf_counter() - started, 3),
                **stopping,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(item["pair_id"], stopping["stop_reason"], record["latency_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
