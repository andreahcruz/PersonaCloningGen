"""48 matched generations: 12 frozen titles, seeds 260 and 261, base and checkpoint 250.

Loads each model once. Does not read the final test or select a best draft.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PANEL = EXP / "FROZEN_DIAGNOSTIC_PANEL.jsonl"
OUT = EXP / "MATCHED_GENERATIONS.jsonl"
SNAPSHOT = Path(
    r"C:\Users\okevi\.cache\huggingface\hub\models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit\snapshots\f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
)


def done_keys() -> set[tuple]:
    if not OUT.is_file():
        return set()
    keys = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        keys.add((row["arm"], row["panel_index"], row["seed"]))
    return keys


def sample(model, tokenizer, instruction: str, seed: int, max_new_tokens: int) -> dict:
    import torch
    from transformers import set_seed

    from host_finetune.checkpoint250_pipeline import WINDOW, count_prompt_tokens
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt_tokens, prompt = count_prompt_tokens(tokenizer, instruction)
    if prompt_tokens + max_new_tokens > WINDOW:
        raise RuntimeError("prompt plus budget exceeds 4096")
    encoded = tokenizer(prompt, return_tensors="pt")
    model.generation_config.max_new_tokens = max_new_tokens
    model.generation_config.max_length = prompt_tokens + max_new_tokens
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
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][input_ids.shape[1] :].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    stopping = stop_metadata(generated, model.generation_config.eos_token_id, max_new_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "answer": answer,
        "generated_token_ids": generated,
        **stopping,
    }


def load_base():
    from unsloth import FastLanguageModel

    from host_finetune.checkpoint250_pipeline import WINDOW

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(SNAPSHOT),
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
    from host_finetune.checkpoint250_pipeline import EXPECTED_SHA256, load_adapter, verify_checkpoint

    if verify_checkpoint() != EXPECTED_SHA256:
        raise RuntimeError("checkpoint 250 hash changed")
    return load_adapter()


def release(model) -> None:
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    panel = [json.loads(line) for line in PANEL.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(panel) != 12:
        raise RuntimeError("panel was not the frozen 12")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    finished = done_keys()
    plan = []
    for arm in ("base", "checkpoint_250"):
        for row in panel:
            for seed in row["seeds"]:
                key = (arm, row["panel_index"], seed)
                if key not in finished:
                    plan.append((arm, row, seed))
    print("pending", len(plan), flush=True)
    handle = OUT.open("a", encoding="utf-8")
    current = None
    model = tokenizer = None
    try:
        for arm, row, seed in plan:
            if arm != current:
                if model is not None:
                    release(model)
                model, tokenizer = load_base() if arm == "base" else load_checkpoint()
                current = arm
            generated = sample(model, tokenizer, row["prompt"], seed, row["max_new_tokens"])
            record = {
                "arm": arm,
                "panel_index": row["panel_index"],
                "source_id": row["id"],
                "group_id": row["group_id"],
                "stratum": row["stratum"],
                "title": row["title"],
                "instruction": row["prompt"],
                "seed": seed,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.15,
                "max_new_tokens": 2008,
                "retrieval": "off",
                "persona": False,
                "format_spec": False,
                "adapter_loaded": arm == "checkpoint_250",
                "base_model_snapshot": str(SNAPSHOT),
                **generated,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(arm, row["panel_index"], seed, generated["stop_reason"], generated["generated_tokens_including_stop"], flush=True)
    finally:
        handle.close()
        if model is not None:
            release(model)


if __name__ == "__main__":
    main()
