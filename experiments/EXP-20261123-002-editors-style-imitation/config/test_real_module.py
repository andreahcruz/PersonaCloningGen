"""Check activation deflation on one real NF4 Llama attention projection.

This does not train, does not write a style adapter, and does not touch checkpoint 250.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "config"))
from editors_math import InputDeflation, content_input_basis, deflate

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
REPORT = EXP / "metrics" / "real_module_deflation.json"
BASIS_PATH = EXP / "metrics" / "real_module_smoke_basis.pt"


def find_q_proj(model):
    for name, module in model.named_modules():
        if name.endswith(".q_proj") and hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            return name, module
    raise RuntimeError("no query projection with LoRA factors")


def main() -> None:
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED), max_seq_length=512, dtype=torch.bfloat16, load_in_4bit=True,
        use_exact_model_name=True, local_files_only=True,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=8, target_modules=["q_proj", "k_proj", "v_proj"], lora_alpha=16, lora_dropout=0.0,
        bias="none", use_gradient_checkpointing="unsloth", random_state=298,
    )
    name, module = find_q_proj(model)
    lora_a = module.lora_A["default"].weight
    lora_b = module.lora_B["default"].weight
    checks = {
        "module": name,
        "lora_a_shape": list(lora_a.shape),
        "lora_b_shape": list(lora_b.shape),
        "initialized_style_b_max_abs": float(lora_b.detach().abs().max()),
        "quantization": "nf4",
        "compute_dtype": "bfloat16",
        "dropout": 0.0,
        "unsloth_note": "A prior run with dropout 0.1 patched 0 QKV layers and its cached step differed from the full forward by 0.82 logit units. This run uses dropout 0 so Unsloth can patch QKV.",
    }
    diagnostic_a = lora_a.detach().clone()
    diagnostic_b = torch.randn_like(lora_b)
    basis, values = content_input_basis(diagnostic_a, diagnostic_b, k=8)
    checks["basis_shape"] = list(basis.shape)
    checks["input_dim"] = int(lora_a.shape[1])
    checks["singular_values"] = [float(item) for item in values]
    checks["diagnostic_copied_into_style_b"] = bool(torch.equal(lora_b.detach(), diagnostic_b))
    if tuple(lora_a.shape) != (8, 4096) or tuple(lora_b.shape) != (4096, 8) or tuple(basis.shape) != (4096, 8):
        raise RuntimeError(f"unexpected shapes: {checks}")

    activation = torch.randn(1, 4, 4096, device=model.device, dtype=torch.bfloat16)
    model.eval()
    with torch.no_grad():
        plain = module(activation)
        zero = InputDeflation(basis, strength=0.0)
        zero.install(module)
        unchanged = module(activation)
        zero.remove()
        full = InputDeflation(basis, strength=1.0)
        seen = {}

        def record(mod, args):
            seen["input"] = args[0].detach()

        full.install(module)
        watcher = module.register_forward_pre_hook(record)
        deflated_out = module(activation)
        watcher.remove()
        full.remove()
    checks["zero_strength_max_abs"] = float((plain - unchanged).abs().max())
    projected = seen["input"]
    residual = projected.float() @ basis.to(projected.device)
    checks["deflated_input_component_max_abs"] = float(residual.abs().max())
    checks["deflation_changes_output"] = bool((plain - deflated_out).abs().max() > 0)

    model.train()
    full.install(module)
    probe = activation.detach().requires_grad_(True)
    loss = module(probe).float().sum()
    loss.backward()
    checks["style_lora_a_grad_at_zero_b"] = lora_a.grad is not None and float(lora_a.grad.abs().sum()) > 0
    checks["style_lora_b_grad"] = lora_b.grad is not None and float(lora_b.grad.abs().sum()) > 0
    checks["input_grad"] = probe.grad is not None and float(probe.grad.abs().sum()) > 0
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        lora_b.add_(torch.randn_like(lora_b) * 0.01)
    again = module(probe.detach().requires_grad_(True)).float().sum()
    again.backward()
    checks["style_lora_a_grad_after_nonzero_b"] = lora_a.grad is not None and float(lora_a.grad.abs().sum()) > 0
    model.zero_grad(set_to_none=True)
    encoded = tokenizer("Write one short sentence.", return_tensors="pt").to(model.device)
    checkpoint_loss = model(input_ids=encoded["input_ids"], labels=encoded["input_ids"]).loss
    checkpoint_loss.backward()
    checks["checkpointed_backward_ran"] = True
    checks["checkpointed_style_lora_a_grad"] = lora_a.grad is not None and float(lora_a.grad.abs().sum()) > 0
    with torch.no_grad():
        lora_b.zero_()
    model.zero_grad(set_to_none=True)
    full.remove()
    model.eval()

    def logits_of(output):
        return output.logits if hasattr(output, "logits") else output[0]

    with torch.no_grad():
        position_ids = torch.arange(encoded["input_ids"].shape[1], device=model.device).unsqueeze(0)
        plain_whole = model(**encoded, position_ids=position_ids, use_cache=False)
        plain_first = model(**encoded, position_ids=position_ids, use_cache=True)
        plain_step = model(
            input_ids=encoded["input_ids"][:, -1:],
            position_ids=position_ids[:, -1:],
            past_key_values=plain_first.past_key_values,
            use_cache=True,
        )
    checks["cache_without_hook_max_abs"] = float((logits_of(plain_whole)[:, -1, :] - logits_of(plain_step)[:, -1, :]).abs().max())
    full.install(module)
    with torch.no_grad():
        position_ids = torch.arange(encoded["input_ids"].shape[1], device=model.device).unsqueeze(0)
        whole = model(**encoded, position_ids=position_ids, use_cache=False)
        first = model(**encoded, position_ids=position_ids, use_cache=True)
        step = model(
            input_ids=encoded["input_ids"][:, -1:],
            position_ids=position_ids[:, -1:],
            past_key_values=first.past_key_values,
            use_cache=True,
        )
    full.remove()

    checks["cache_last_logit_max_abs"] = float((logits_of(whole)[:, -1, :] - logits_of(step)[:, -1, :]).abs().max())
    checks["model_forward_hook_effect"] = float((logits_of(whole)[:, -1, :] - logits_of(plain_whole)[:, -1, :]).abs().max())
    checks["cached_step_hook_effect"] = float((logits_of(step)[:, -1, :] - logits_of(plain_step)[:, -1, :]).abs().max())

    BASIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"module": name, "basis": basis.cpu(), "k": 8, "rank": 8, "alpha": 16}, BASIS_PATH)
    loaded = torch.load(BASIS_PATH, map_location="cpu", weights_only=True)
    reloaded = deflate(activation.float().cpu(), loaded["basis"], strength=1.0)
    direct = deflate(activation.float().cpu(), basis.cpu(), strength=1.0)
    checks["save_load_max_abs"] = float((reloaded - direct).abs().max())
    checks["diagnostic_adapter_saved"] = False
    checks["style_adapter_path"] = None
    checks["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    checks["pass"] = all([
        checks["zero_strength_max_abs"] == 0.0,
        checks["initialized_style_b_max_abs"] == 0.0,
        checks["diagnostic_copied_into_style_b"] is False,
        checks["deflated_input_component_max_abs"] < 1e-2,
        checks["deflation_changes_output"],
        checks["style_lora_b_grad"],
        checks["style_lora_a_grad_after_nonzero_b"],
        checks["checkpointed_style_lora_a_grad"],
        checks["input_grad"],
        checks["cache_last_logit_max_abs"] < 1e-2 or checks["cache_without_hook_max_abs"] > 1e-2,
        checks["model_forward_hook_effect"] > 1e-3,
        checks["save_load_max_abs"] == 0.0,
    ])
    REPORT.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if not checks["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
