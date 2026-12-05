"""EDITORS deflation through stock Transformers and PEFT, without importing Unsloth."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "config"))
from editors_math import InputDeflation, content_input_basis, deflate

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
REPORT = EXP / "metrics" / "transformers_deflation.json"


def main() -> None:
    if "unsloth" in sys.modules:
        raise SystemExit("unsloth was imported")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED,
        local_files_only=True,
        device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
    )
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj"], task_type="CAUSAL_LM",
    ))
    modules = [(name, module) for name, module in model.named_modules() if name.endswith(("q_proj", "k_proj", "v_proj")) and hasattr(module, "lora_A")]
    if len(modules) != 96:
        raise RuntimeError(f"expected 96 qkv modules, found {len(modules)}")
    name, module = modules[0]
    lora_a = module.lora_A["default"].weight
    lora_b = module.lora_B["default"].weight
    diagnostic_b = torch.randn_like(lora_b)
    basis, _ = content_input_basis(lora_a.detach(), diagnostic_b, k=8)
    encoded = tokenizer("Write one short sentence.", return_tensors="pt").to(model.device)
    model.eval()
    position_ids = torch.arange(encoded["input_ids"].shape[1], device=model.device).unsqueeze(0)
    with torch.no_grad():
        plain = model(**encoded, position_ids=position_ids, use_cache=False)
        plain_cached = model(**encoded, position_ids=position_ids, use_cache=True)
        plain_step = model(
            input_ids=encoded["input_ids"][:, -1:],
            position_ids=position_ids[:, -1:],
            past_key_values=plain_cached.past_key_values,
            use_cache=True,
        )
    zero_hooks = []
    for _, item in modules:
        hook = InputDeflation(basis, strength=0.0)
        hook.install(item)
        zero_hooks.append(hook)
    with torch.no_grad():
        zero = model(**encoded, position_ids=position_ids, use_cache=False)
    for hook in zero_hooks:
        hook.remove()
    calls = {"count": 0}

    def count_and_deflate(mod, args):
        calls["count"] += 1
        projected = deflate(args[0], basis.to(args[0].device), strength=1.0)
        return (projected, *args[1:])

    handles = [item.register_forward_pre_hook(count_and_deflate) for _, item in modules]
    with torch.no_grad():
        changed = model(**encoded, position_ids=position_ids, use_cache=False)
        first = model(**encoded, position_ids=position_ids, use_cache=True)
        step = model(
            input_ids=encoded["input_ids"][:, -1:],
            position_ids=position_ids[:, -1:],
            past_key_values=first.past_key_values,
            use_cache=True,
        )
    for handle in handles:
        handle.remove()
    model.train()
    model.gradient_checkpointing_enable()
    for _, item in modules:
        InputDeflation(basis, strength=1.0).install(item)
    with torch.no_grad():
        lora_b.add_(torch.randn_like(lora_b) * 0.01)
    loss = model(input_ids=encoded["input_ids"], labels=encoded["input_ids"]).loss
    loss.backward()
    report = {
        "loader": "transformers+peft+bitsandbytes; unsloth not imported",
        "qkv_modules": len(modules),
        "first_module": name,
        "basis_shape": list(basis.shape),
        "hook_calls": calls["count"],
        "zero_strength_max_abs": float((plain.logits - zero.logits).abs().max()),
        "nonzero_logit_max_abs": float((plain.logits - changed.logits).abs().max()),
        "cache_without_hook_max_abs": float((plain.logits[:, -1, :] - plain_step.logits[:, -1, :]).abs().max()),
        "cache_last_logit_max_abs": float((changed.logits[:, -1, :] - step.logits[:, -1, :]).abs().max()),
        "style_lora_a_grad": lora_a.grad is not None and float(lora_a.grad.abs().sum()) > 0,
        "style_lora_b_grad": lora_b.grad is not None and float(lora_b.grad.abs().sum()) > 0,
        "checkpointing": True,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }
    saved = EXP / "metrics" / "transformers_smoke_basis.pt"
    torch.save({"basis": basis.cpu(), "synthetic": True}, saved)
    loaded = torch.load(saved, map_location="cpu", weights_only=True)
    report["save_load_max_abs"] = float((loaded["basis"] - basis.cpu()).abs().max())
    report["pass"] = all([
        report["hook_calls"] >= 96,
        report["zero_strength_max_abs"] < 1e-3,
        report["nonzero_logit_max_abs"] > 1e-3,
        report["cache_last_logit_max_abs"] < 1e-2,
        report["style_lora_a_grad"],
        report["style_lora_b_grad"],
        report["save_load_max_abs"] == 0.0,
    ])
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
