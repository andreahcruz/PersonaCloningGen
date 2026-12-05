"""One draft per frozen test row for the base model and checkpoint 250.

Resumes on (arm, prompt_id). Does not score and does not select a best draft.
The smoke command uses a non-test instruction and does not open the test file.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
TEST = ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl"
OUT = EXP / "FINAL_GENERATIONS.jsonl"
SMOKE = EXP / "raw" / "smoke_base.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261117-001-production-inference/config"))

from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P  # noqa: E402


def done_keys() -> set[tuple]:
    if not OUT.is_file():
        return set()
    keys = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            keys.add((row["arm"], row["prompt_id"]))
    return keys


def generate_one(model, tokenizer, instruction: str, seed: int, max_new_tokens: int) -> dict:
    import torch
    from budget_pilot import WINDOW
    from host_finetune.generation_diagnostics import stop_metadata
    from transformers import set_seed

    set_seed(seed)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + max_new_tokens > WINDOW:
        raise RuntimeError("prompt plus budget exceeds 4096")
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][input_ids.shape[1]:].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    stopping = stop_metadata(generated, model.generation_config.eos_token_id, max_new_tokens)
    return {
        "answer": answer,
        "prompt_tokens": prompt_tokens,
        "generated_token_ids": generated,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "repetition_penalty": REPETITION_PENALTY,
        "max_new_tokens": max_new_tokens,
        **stopping,
    }


def load_base():
    from unsloth import FastLanguageModel

    from host_finetune.checkpoint250_pipeline import WINDOW, base_model_snapshot

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_snapshot(),
        max_seq_length=WINDOW,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    if getattr(model, "peft_config", None):
        raise RuntimeError("base load included a LoRA adapter")
    return model, tokenizer


def load_checkpoint():
    from host_finetune.checkpoint250_pipeline import load_adapter

    model, tokenizer = load_adapter()
    return model, tokenizer


def release(model) -> None:
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def smoke() -> None:
    model, tokenizer = load_base()
    try:
        generated = generate_one(
            model,
            tokenizer,
            "Write a blog post in the style of Jason Lemkin about: a non-held-out smoke sentence",
            1,
            24,
        )
    finally:
        release(model)
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps({
        "arm": "base",
        "adapter_loaded": False,
        "prompt_id": "smoke-not-a-test-row",
        "seed": 1,
        "max_new_tokens": 24,
        "stop_reason": generated["stop_reason"],
        "generated_tokens_including_stop": generated["generated_tokens_including_stop"],
        "answer_chars": len(generated["answer"]),
    }, indent=2) + "\n", encoding="utf-8")
    print("smoke", generated["stop_reason"], generated["generated_tokens_including_stop"], flush=True)


def main() -> None:
    if "--smoke" in sys.argv:
        smoke()
        return
    prompts = [json.loads(line) for line in TEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prompts) != 32:
        raise RuntimeError("frozen test is not 32 rows")
    finished = done_keys()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for arm, loader in (("base", load_base), ("checkpoint_250", load_checkpoint)):
        pending = [row for row in prompts if (arm, row["prompt_id"]) not in finished]
        print("pending", arm, len(pending), flush=True)
        if not pending:
            continue
        model, tokenizer = loader()
        try:
            with OUT.open("a", encoding="utf-8") as handle:
                for row in pending:
                    generated = generate_one(model, tokenizer, row["instruction"], row["seed"], row["max_new_tokens"])
                    record = {
                        "arm": arm,
                        "prompt_id": row["prompt_id"],
                        "source_id": row["id"],
                        "group_id": row["group_id"],
                        "stratum": row["stratum"],
                        "title": row["title"],
                        "seed": row["seed"],
                        "adapter_sha256": None if arm == "base" else "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
                        "adapter_loaded": arm != "base",
                        "retrieval": False,
                        "persona": False,
                        "format_profile": False,
                        **generated,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(arm, row["prompt_id"], generated["stop_reason"], generated["generated_tokens_including_stop"], flush=True)
        finally:
            release(model)
    written = done_keys()
    if len(written) != 64:
        raise RuntimeError(f"expected 64 drafts, found {len(written)}")
    print("complete", len(written), flush=True)


if __name__ == "__main__":
    main()
