"""Reuse one loaded base model across two independent adapters.

Trains a few steps, drops the adapter and optimizer, initializes a new adapter
with the same seed, and checks that the new adapter does not keep the trained
weights and that the frozen base weights do not move.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "config"))

from bench_train import REPOS, collate, load_unsloth  # noqa: E402


def lora_vector(model):
    import torch

    pieces = []
    names = []
    for name, param in model.named_parameters():
        if "lora_" not in name or not param.requires_grad:
            continue
        names.append(name)
        pieces.append(param.detach().float().cpu().reshape(-1)[:16])
    if not pieces:
        raise RuntimeError("no trainable LoRA parameters")
    return names, torch.cat(pieces)


def base_norm(model) -> float:
    for name, param in model.named_parameters():
        if name.endswith("layers.0.self_attn.q_proj.weight") or name.endswith("layers.0.self_attn.q_proj.base_layer.weight"):
            return float(param.detach().float().norm())
    raise RuntimeError("could not find a frozen q_proj weight")


def main() -> None:
    import torch

    model, tokenizer, load_seconds, first_adapter_seconds = load_unsloth(
        REPOS["1b"], "bf16", 2048, True, 29804,
    )
    names, initial = lora_vector(model)
    frozen = base_norm(model)
    payload = json.loads((EXP / "raw/bench_sequences.json").read_text(encoding="utf-8"))
    batch = [row for row in payload["sequences"]["context"] if row["medium"] == "x"][:2]
    tensors = collate(batch, int(tokenizer.pad_token_id), 2048)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5)
    for _step in range(2):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            input_ids=tensors["input_ids"].to(model.device),
            attention_mask=tensors["attention_mask"].to(model.device),
            labels=tensors["labels"].to(model.device),
        )
        outputs.loss.backward()
        optimizer.step()
    _names, trained = lora_vector(model)
    del optimizer, params, outputs
    torch.cuda.empty_cache()
    adapter_name = model.active_adapter
    if isinstance(adapter_name, (set, list, tuple)):
        adapter_name = next(iter(adapter_name))
    started = time.perf_counter()
    reset_modules = 0
    for module in model.modules():
        if hasattr(module, "reset_lora_parameters") and hasattr(module, "lora_A"):
            module.reset_lora_parameters(adapter_name, True)
            reset_modules += 1
    for param in model.parameters():
        param.grad = None
    torch.cuda.synchronize()
    reuse_seconds = time.perf_counter() - started
    if reset_modules == 0:
        raise RuntimeError("no LoRA modules accepted reset_lora_parameters")
    new_names, reset = lora_vector(model)
    fresh_optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=2e-5)
    report = {
        "load_seconds": round(load_seconds, 3),
        "first_adapter_seconds": round(first_adapter_seconds, 3),
        "reuse_seconds": round(reuse_seconds, 3),
        "reset_modules": reset_modules,
        "method": "in-place reset_lora_parameters; new AdamW; base model stays loaded. Unsloth get_peft_model after delete_adapter raises KeyError: default.",
        "lora_names_match": names == new_names,
        "max_abs_reset_versus_trained": round(float((reset - trained).abs().max()), 6),
        "max_abs_reset_versus_initial": round(float((reset - initial).abs().max()), 6),
        "base_norm_delta": round(base_norm(model) - frozen, 8),
        "fresh_optimizer_state_empty": fresh_optimizer.state == {},
        "trained_moved": float((trained - initial).abs().max()) > 1e-6,
    }
    report["no_trained_weight_carryover"] = report["max_abs_reset_versus_trained"] > 1e-4
    report["base_unchanged"] = abs(report["base_norm_delta"]) == 0
    (EXP / "metrics/adapter_reuse.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["no_trained_weight_carryover"] or not report["base_unchanged"]:
        raise SystemExit("adapter reuse failed the contamination check")


if __name__ == "__main__":
    main()
