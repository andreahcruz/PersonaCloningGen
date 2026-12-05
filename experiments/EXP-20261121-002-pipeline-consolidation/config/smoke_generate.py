"""Two short checkpoint-250 samples in one load. Retrieval stays off."""
from __future__ import annotations

import gc
import json

from unsloth import FastLanguageModel
import torch
from transformers import set_seed

from host_finetune.checkpoint250_pipeline import (
    CHECKPOINT,
    GenerationRequest,
    assert_context_fits,
    count_prompt_tokens,
    render_instruction,
    verify_checkpoint,
)
from host_finetune.generation_diagnostics import stop_metadata


def once(model, tokenizer, seed: int) -> dict:
    request = GenerationRequest(topic="making the first sales hire", max_new_tokens=16, seed=seed)
    rendered = render_instruction(request)
    set_seed(seed)
    tokens, prompt = count_prompt_tokens(tokenizer, rendered["instruction"])
    assert_context_fits(tokens, 16, request.window)
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=16,
            do_sample=True,
            temperature=request.temperature,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][input_ids.shape[1]:].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    stopping = stop_metadata(generated, model.generation_config.eos_token_id, 16)
    return {"seed": seed, "prompt_tokens": tokens, "token_ids": generated, "answer": answer, **stopping, "validation_status": rendered["validation_status"]}


def main() -> None:
    digest = verify_checkpoint()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(CHECKPOINT),
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    if not getattr(model, "peft_config", None):
        raise SystemExit("adapter was not loaded")
    try:
        first = once(model, tokenizer, 250)
        second = once(model, tokenizer, 250)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report = {
        "adapter_sha256": digest,
        "backend": "checkpoint_250_qlora",
        "retrieval": "off",
        "reproducible_token_ids": first["token_ids"] == second["token_ids"],
        "first": first,
        "second_answer": second["answer"],
    }
    out = __import__("pathlib").Path(__file__).resolve().parents[1] / "raw" / "smoke_generation.json"
    out.write_text(json.dumps(report), encoding="utf-8")
    print(json.dumps({"reproducible_token_ids": report["reproducible_token_ids"], "answer": first["answer"], "stop_reason": first["stop_reason"], "prompt_tokens": first["prompt_tokens"], "adapter_sha256": digest}))


if __name__ == "__main__":
    main()
