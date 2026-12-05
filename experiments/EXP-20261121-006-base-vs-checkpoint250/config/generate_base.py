"""Generate the four saved production topics with the pinned base model only.

Same prompts, seeds, decoding, chat template, and Unsloth 4-bit path as
checkpoint250_pipeline.complete. No adapter is loaded.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/EXP-20261121-003-end-to-end-readiness/raw/production_generations.jsonl"
SNAPSHOT = Path(
    r"C:\Users\okevi\.cache\huggingface\hub\models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit\snapshots\f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
)
EXPECTED_SNAPSHOT = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
IDS = ["dear-revops", "dear-usage", "procurement", "second-product"]


def main() -> None:
    import gc

    import torch
    from transformers import set_seed
    from unsloth import FastLanguageModel

    from host_finetune.checkpoint250_pipeline import WINDOW, count_prompt_tokens
    from host_finetune.generation_diagnostics import stop_metadata

    if EXPECTED_SNAPSHOT not in str(SNAPSHOT):
        raise SystemExit("base snapshot id is not the pinned checkpoint-250 base")
    if not SNAPSHOT.is_dir():
        raise SystemExit(f"base snapshot is not on disk: {SNAPSHOT}")
    saved = {
        json.loads(line)["id"]: json.loads(line)
        for line in SOURCE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(SNAPSHOT),
        max_seq_length=WINDOW,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    if getattr(model, "peft_config", None):
        raise SystemExit("a LoRA adapter was loaded; this run is base model only")
    out = EXP / "raw" / "base_generations.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for draft_id in IDS:
            row = saved[draft_id]
            instruction = row["instruction"]
            seed = int(row["seed"])
            max_new_tokens = int(row["max_new_tokens"])
            set_seed(seed)
            prompt_tokens, prompt = count_prompt_tokens(tokenizer, instruction)
            if prompt_tokens + max_new_tokens > WINDOW:
                raise SystemExit("prompt plus budget exceeds the 4096 window")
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
                    temperature=float(row["temperature"]),
                    top_p=float(row["top_p"]),
                    repetition_penalty=float(row["repetition_penalty"]),
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated = output[0][input_ids.shape[1] :].tolist()
            answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
            stopping = stop_metadata(generated, model.generation_config.eos_token_id, max_new_tokens)
            record = {
                "id": draft_id,
                "arm": "base",
                "instruction": instruction,
                "seed": seed,
                "temperature": row["temperature"],
                "top_p": row["top_p"],
                "repetition_penalty": row["repetition_penalty"],
                "max_new_tokens": max_new_tokens,
                "retrieval": "off",
                "persona": False,
                "format_spec": False,
                "base_model_snapshot": str(SNAPSHOT),
                "adapter_loaded": False,
                "prompt_tokens": prompt_tokens,
                "answer": answer,
                **stopping,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(draft_id, stopping.get("stop_reason"), stopping.get("generated_tokens_including_stop"), len(answer), flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
