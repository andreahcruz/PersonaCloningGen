"""Title-only development generation. Does not read held-out article bodies."""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WINDOW = 8192
MAX_NEW = 2008
SOURCE = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED_250 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PRIOR = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/PAIRED_GENERATIONS.jsonl"
OUT = EXP / "PAIRED_GENERATIONS.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def complete(model, tokenizer, instruction: str, seed: int) -> dict:
    import torch
    from transformers import set_seed
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW > WINDOW:
        raise RuntimeError(f"prompt {prompt_tokens} plus {MAX_NEW} exceeds {WINDOW}")
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=MAX_NEW,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][prompt_tokens:].tolist()
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return {"answer": text, "prompt_tokens": prompt_tokens, **stop_metadata(new_tokens, model.generation_config.eos_token_id, MAX_NEW)}


def copy_checkpoint(stage: str) -> None:
    topics = {
        row["prompt_id"]: row
        for row in read_jsonl(TOPICS)
        if row["stage"] == stage and row["condition"] == "p0"
    }
    have = {(row.get("arm"), row.get("prompt_id"), row.get("stage")) for row in read_jsonl(OUT)}
    copied = 0
    with OUT.open("a", encoding="utf-8") as handle:
        for row in read_jsonl(PRIOR):
            topic = topics.get(row.get("prompt_id"))
            if row.get("arm") != "checkpoint_250" or row.get("stage") != stage or topic is None:
                continue
            if (row["arm"], row["prompt_id"], stage) in have:
                continue
            if row.get("instruction") != topic["instruction"] or row.get("seed") != topic["seed"]:
                continue
            if row.get("adapter_sha256") != EXPECTED_250:
                continue
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            copied += 1
    print("copied checkpoint drafts", copied, flush=True)


def main() -> None:
    stage = sys.argv[1]
    arms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["checkpoint_250", "title", "content"]
    plan = json.loads((EXP / "metrics" / "training_plan.json").read_text(encoding="utf-8"))
    paths = {
        "title": EXP / "snapshots" / "title" / f"step-{plan['max_steps']}",
        "content": EXP / "snapshots" / "content" / f"step-{plan['max_steps']}",
    }
    if "checkpoint_250" in arms:
        copy_checkpoint(stage)
    topics = [row for row in read_jsonl(TOPICS) if row["stage"] == stage and row["condition"] == "p0"]
    done = {(row.get("arm"), row.get("prompt_id"), row.get("stage")) for row in read_jsonl(OUT)}
    import torch
    from unsloth import FastLanguageModel

    for arm in arms:
        if arm == "checkpoint_250":
            continue
        pending = [topic for topic in topics if (arm, topic["prompt_id"], stage) not in done]
        if not pending:
            print("skip", arm, flush=True)
            continue
        path = paths[arm]
        digest = sha256_file(path / "adapter_model.safetensors")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(path),
            max_seq_length=WINDOW,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        with OUT.open("a", encoding="utf-8") as handle:
            for topic in pending:
                started = time.perf_counter()
                generated = complete(model, tokenizer, topic["instruction"], topic["seed"])
                record = {
                    "arm": arm,
                    "condition": "p0",
                    "stage": stage,
                    "prompt_id": topic["prompt_id"],
                    "source_id": topic["id"],
                    "group_id": topic["group_id"],
                    "stratum": topic["stratum"],
                    "title": topic["title"],
                    "seed": topic["seed"],
                    "instruction": topic["instruction"],
                    "adapter_sha256": digest,
                    "seconds": round(time.perf_counter() - started, 2),
                    **generated,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(stage, arm, topic["prompt_id"], record["seconds"], record.get("stop_reason"), flush=True)
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
