"""Four-step memory and throughput probe. No adapter is saved."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"


def main() -> None:
    if "unsloth" in sys.modules:
        raise SystemExit("unsloth was imported")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.1, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj"], task_type="CAUSAL_LM",
    ))
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    text = "The company reported a larger contract and kept the same sales process. " * 80
    batch = tokenizer(text, truncation=True, max_length=1000, return_tensors="pt")
    batch = {key: value.to(model.device) for key, value in batch.items()}
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses = []
    for _ in range(4):
        loss = model(**batch, labels=batch["input_ids"]).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    report = {
        "steps": 4,
        "tokens": int(batch["input_ids"].shape[1]),
        "seconds": round(elapsed, 2),
        "seconds_per_step": round(elapsed / 4, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "losses": [round(item, 4) for item in losses],
        "dropout": 0.1,
        "rank": 8,
        "alpha": 16,
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
