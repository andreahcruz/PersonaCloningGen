"""Measure one real optimizer update at 2048, 3072, and 4096.

The hypothesis under test: EXP-20261201-005 allocated under the 16303 MiB card
at 4096, while the caching allocator reserved more than the card. expandable_segments
is the corrective setting. 6144 is not repeated. The fresh adapter is not saved.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CARD_MIB = 16303


def nvidia_query() -> dict:
    basic = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    detail = subprocess.check_output(["nvidia-smi", "-q", "-d", "MEMORY"], text=True, errors="replace")
    used_lines = []
    for line in detail.splitlines():
        if "Used" in line or "Total" in line or "Shared" in line or "FB" in line or "BAR1" in line:
            used_lines.append(line.strip())
    return {
        "dedicated_used_mib": float(basic[0]),
        "dedicated_total_mib": float(basic[1]),
        "nvidia_memory_lines": used_lines[:16],
    }


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def fresh(base):
    torch.manual_seed(29870)
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=TARGETS,
    ))
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def one_update(model, length: int) -> dict:
    ids = torch.arange(length, device=model.device) % 1000
    ids = ids.unsqueeze(0) + 100
    attention = torch.ones_like(ids)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    started = time.perf_counter()
    before = nvidia_query()
    # Two microbatches, one optimizer step. The second backward is accumulation.
    loss_value = 0.0
    for _ in range(2):
        logits = model(input_ids=ids, attention_mask=attention).logits[:, :-1, :].float()
        target = ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
        (loss / 2).backward()
        loss_value += float(loss.detach()) / 2
        del logits, loss
    grad = torch.nn.utils.clip_grad_norm_(params, 0.3)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    seconds = time.perf_counter() - started
    after = nvidia_query()
    allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
    reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
    del optimizer
    torch.cuda.empty_cache()
    return {
        "length": length,
        "microbatches": 2,
        "loss": round(loss_value, 4),
        "grad_norm": round(float(grad), 4),
        "seconds": round(seconds, 3),
        "tokens_per_second": round((length * 2) / seconds, 1),
        "torch_peak_allocated_mib": round(allocated, 1),
        "torch_peak_reserved_mib": round(reserved, 1),
        "dedicated_before_mib": before["dedicated_used_mib"],
        "dedicated_after_mib": after["dedicated_used_mib"],
        "dedicated_total_mib": after["dedicated_total_mib"],
        "reserved_minus_dedicated_mib": round(reserved - after["dedicated_total_mib"], 1),
        "allocated_fits_dedicated": allocated <= CARD_MIB,
        "reserved_fits_dedicated": reserved <= CARD_MIB,
        "nvidia_memory_lines": after["nvidia_memory_lines"],
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
    }


def main() -> None:
    base = load_base()
    model = fresh(base)
    report = []
    for length in (2048, 3072, 4096):
        try:
            record = one_update(model, length)
            record["status"] = "ok"
        except RuntimeError as exc:
            record = {"length": length, "status": "failed", "error": str(exc)[:400], "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")}
        report.append(record)
        print(json.dumps(record), flush=True)
        if record["status"] != "ok":
            break
    destination = EXP / "metrics/capacity_probe.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    del model, base
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
