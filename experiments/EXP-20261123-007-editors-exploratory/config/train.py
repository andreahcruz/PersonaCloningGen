"""Bounded EDITORS training on the Transformers and PEFT path. Unsloth is not imported."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EXP = Path(__file__).resolve().parents[1]
MATH = Path(__file__).resolve().parents[2] / "EXP-20261123-002-editors-style-imitation" / "config"
sys.path.insert(0, str(MATH))
from editors_math import InputDeflation, content_input_basis

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
MAX_STEPS = 30
MAX_LENGTH = 256


def load_model():
    if "unsloth" in sys.modules:
        raise SystemExit("unsloth was imported")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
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
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    return tokenizer, model


def qkv(model):
    return [(name, module) for name, module in model.named_modules() if name.endswith(("q_proj", "k_proj", "v_proj")) and hasattr(module, "lora_A")]


def batches(tokenizer, texts: list[str]):
    encoded = []
    for text in texts:
        item = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        if item["input_ids"].shape[1] < 8:
            continue
        encoded.append(item)
    return encoded


def train(model, tokenizer, texts: list[str], hooks=None) -> list[float]:
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4, weight_decay=0.01)
    losses = []
    rows = batches(tokenizer, texts)
    step = 0
    while step < MAX_STEPS:
        for row in rows:
            if step >= MAX_STEPS:
                break
            batch = {key: value.to(model.device) for key, value in row.items()}
            loss = model(**batch, labels=batch["input_ids"]).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            step += 1
            if step % 5 == 0:
                print("step", step, "loss", round(losses[-1], 4), flush=True)
    if hooks:
        for hook in hooks:
            hook.remove()
    return losses


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "raw" / "neutral_statements.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    statements = [row["statement"] for row in rows]
    by_doc = {}
    for row in rows:
        by_doc.setdefault(row["id"], row["style_text"])
    style_texts = list(by_doc.values())
    tokenizer, model = load_model()
    modules = qkv(model)
    if len(modules) != 96:
        raise RuntimeError(f"expected 96 modules, found {len(modules)}")
    diagnostic_loss = train(model, tokenizer, statements)
    bases = {}
    skipped = []
    for name, module in modules:
        factor_a = module.lora_A["default"].weight.detach().float().cpu()
        factor_b = module.lora_B["default"].weight.detach().float().cpu()
        if torch.count_nonzero(factor_b) == 0:
            skipped.append(name)
            continue
        basis, _ = content_input_basis(factor_a, factor_b, k=8)
        bases[name] = basis
    diagnostic_dir = EXP / "raw" / "diagnostic_adapter"
    model.save_pretrained(diagnostic_dir)
    torch.save({"bases": bases, "learned": True}, EXP / "metrics" / "learned_bases.pt")
    del model
    torch.cuda.empty_cache()
    tokenizer, plain = load_model()
    plain_loss = train(plain, tokenizer, style_texts)
    plain_dir = EXP / "raw" / "style_plain_adapter"
    plain.save_pretrained(plain_dir)
    del plain
    torch.cuda.empty_cache()
    tokenizer, deflated = load_model()
    hooks = []
    for name, module in qkv(deflated):
        if name not in bases:
            continue
        hook = InputDeflation(bases[name], strength=1.0)
        hook.install(module)
        hooks.append(hook)
    deflated_loss = train(deflated, tokenizer, style_texts, hooks=hooks)
    deflated_dir = EXP / "raw" / "style_deflated_adapter"
    deflated.save_pretrained(deflated_dir)
    peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
    report = {
        "statements": len(statements),
        "style_documents": len(style_texts),
        "max_steps": MAX_STEPS,
        "modules": 96,
        "learned_bases": len(bases),
        "zero_b_modules": len(skipped),
        "diagnostic_loss_last": diagnostic_loss[-1],
        "plain_loss_last": plain_loss[-1],
        "deflated_loss_last": deflated_loss[-1],
        "peak_allocated_mib": round(peak, 1),
        "diagnostic_sha256": file_hash(diagnostic_dir),
        "plain_sha256": file_hash(plain_dir),
        "deflated_sha256": file_hash(deflated_dir),
        "dropout": 0.0,
        "paper_dropout": 0.1,
    }
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
