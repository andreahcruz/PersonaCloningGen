"""Bounded EDITORS training toward the published schedule. Unsloth is not imported."""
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


def load_model(tokenizer):
    if "unsloth" in sys.modules:
        raise SystemExit("unsloth was imported")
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
    return model


def qkv(model):
    return [
        (name, module) for name, module in model.named_modules()
        if name.endswith(("q_proj", "k_proj", "v_proj")) and hasattr(module, "lora_A")
    ]


def encoded(tokenizer, texts: list[str], limit: int) -> list[dict]:
    rows = []
    for text in texts:
        item = tokenizer(text, truncation=True, max_length=limit, return_tensors="pt")
        if int(item["input_ids"].shape[1]) >= 8:
            rows.append(item)
    return rows


def train(model, tokenizer, texts: list[str], steps: int, hooks=None) -> list[float]:
    torch.manual_seed(298)
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=2e-4, weight_decay=0.01,
    )
    rows = encoded(tokenizer, texts, 1000)
    if not rows:
        raise RuntimeError("no training rows")
    warm = max(1, int(round(0.05 * steps)))
    losses = []
    step = 0
    while step < steps:
        for row in rows:
            if step >= steps:
                break
            scale = (step + 1) / warm if step < warm else 1.0
            for group in optimizer.param_groups:
                group["lr"] = 2e-4 * scale
            batch = {key: value.to(model.device) for key, value in row.items()}
            loss = model(**batch, labels=batch["input_ids"]).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            step += 1
            if step % 25 == 0 or step == steps:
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


def random_bases(names: list[str], width: int) -> dict:
    generator = torch.Generator().manual_seed(298)
    bases = {}
    for name in names:
        matrix = torch.randn(width, 8, generator=generator)
        bases[name], _ = torch.linalg.qr(matrix)
    return bases


def main() -> None:
    if not (EXP / "metrics" / "budget.json").exists():
        raise SystemExit("budget missing")
    budget = json.loads((EXP / "metrics" / "budget.json").read_text(encoding="utf-8"))
    cap = int(budget["max_steps_per_adapter"])
    rows = [
        json.loads(line) for line in (EXP / "raw" / "neutral_statements.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    statements = [row["statement"] for row in rows]
    by_doc = {}
    for row in rows:
        by_doc.setdefault(row["id"], row["style_text"])
    style_texts = [by_doc[key] for key in sorted(by_doc)]
    diagnostic_steps = min(cap, int(budget["diagnostic_epochs"]) * len(statements))
    style_steps = min(cap, int(budget["style_epochs"]) * len(style_texts))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    report = {
        "statements": len(statements),
        "style_documents": len(style_texts),
        "diagnostic_steps": diagnostic_steps,
        "style_steps": style_steps,
        "dropout": 0.1,
        "max_length": 1000,
    }
    diagnostic_dir = EXP / "raw" / "diagnostic_adapter"
    basis_path = EXP / "metrics" / "learned_bases.pt"
    if basis_path.exists() and diagnostic_dir.exists():
        bases = torch.load(basis_path, map_location="cpu", weights_only=False)["bases"]
        print("diagnostic already saved", flush=True)
    else:
        model = load_model(tokenizer)
        modules = qkv(model)
        if len(modules) != 96:
            raise RuntimeError(f"expected 96 modules, found {len(modules)}")
        diagnostic_loss = train(model, tokenizer, statements, diagnostic_steps)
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
        if len(bases) != 96:
            raise RuntimeError(f"expected 96 bases, found {len(bases)}")
        model.save_pretrained(diagnostic_dir)
        torch.save({"bases": bases, "learned": True, "zero_b_modules": skipped}, basis_path)
        report["diagnostic_loss_last"] = diagnostic_loss[-1]
        del model
        torch.cuda.empty_cache()
    width = next(iter(bases.values())).shape[0]
    random = random_bases(list(bases), width)
    torch.save({"bases": random, "learned": False}, EXP / "metrics" / "random_bases.pt")
    jobs = (
        ("style_plain_adapter", None),
        ("style_deflated_adapter", bases),
        ("style_random_adapter", random),
    )
    for folder, hook_bases in jobs:
        target = EXP / "raw" / folder
        if (target / "adapter_model.safetensors").exists():
            print(folder, "already saved", flush=True)
            continue
        model = load_model(tokenizer)
        hooks = []
        if hook_bases is not None:
            named = dict(qkv(model))
            for name, basis in hook_bases.items():
                hook = InputDeflation(basis, strength=1.0)
                hook.install(named[name])
                hooks.append(hook)
            if len(hooks) != 96:
                raise RuntimeError(f"{folder} installed {len(hooks)} hooks")
        losses = train(model, tokenizer, style_texts, style_steps, hooks=hooks)
        model.save_pretrained(target)
        report[folder] = {"loss_last": losses[-1], "sha256": file_hash(target), "steps": style_steps}
        del model
        torch.cuda.empty_cache()
    report["diagnostic_sha256"] = file_hash(diagnostic_dir)
    report["learned_bases"] = len(bases)
    report["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    (EXP / "metrics" / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
