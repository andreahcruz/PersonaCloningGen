"""One continuous SFT run, with a lower-learning-rate branch from step 32.

This does not replace the overnight checkpoints. It trains a fresh adapter
from the same seed and the same example order, and keeps one optimizer for
the 2e-5 path. The 5e-6 branch restores that optimizer at step 32 and changes
only the learning rate.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import unsloth  # noqa: F401  # import before transformers and peft

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PREV = ROOT / "experiments/EXP-20261204-002-arch-search"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PREV / "config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from bench_train import REPOS, collate, load_unsloth  # noqa: E402
from train_search import generate_chunk, lora_b_norm, reset_lora  # noqa: E402

CAP = 2048
SEED = 29805


def run_steps(model, optimizer, rows, pad_id, start: int, stop: int, lr: float) -> list[float]:
    import torch

    for group in optimizer.param_groups:
        group["lr"] = lr
    losses = []
    cursor = start * 2
    for _step in range(start, stop):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _micro in range(2):
            chunk = [rows[cursor % len(rows)]]
            cursor += 1
            batch = collate(chunk, pad_id, CAP)
            if batch is None:
                continue
            outputs = model(
                input_ids=batch["input_ids"].to(model.device),
                attention_mask=batch["attention_mask"].to(model.device),
                labels=batch["labels"].to(model.device),
            )
            (outputs.loss / 2).backward()
            step_loss += float(outputs.loss.detach().float().item()) / 2
            del outputs
        torch.nn.utils.clip_grad_norm_((param for param in model.parameters() if param.requires_grad), 0.3)
        optimizer.step()
        losses.append(step_loss)
    return losses


def save_adapter(model, config_id: str, name: str) -> None:
    destination = EXP / "raw/adapters" / config_id / name
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination)


def generate_saved(model, tokenizer, config_id: str, names: list[str]) -> None:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    caps = json.loads((PREV / "metrics/generation_config.json").read_text(encoding="utf-8"))
    prompts = json.loads((PREV / "raw/eval_round1" / f"{config_id}.json").read_text(encoding="utf-8"))
    prompts = [row for row in prompts if row["medium"] == "blog" or config_id.startswith("joint")]
    pad_id = int(tokenizer.pad_token_id)
    stops = [int(tokenizer.eos_token_id)]
    out = EXP / "raw/diagnostic_generations.jsonl"
    for name in names:
        state = load_file(EXP / "raw/adapters" / config_id / name / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        by_medium: dict[str, list] = {}
        for row in prompts:
            by_medium.setdefault(row["medium"], []).append(row)
        for medium, group in by_medium.items():
            batch_size = {"x": 8, "linkedin": 4, "blog": 2}[medium]
            for start in range(0, len(group), batch_size):
                chunk = group[start:start + batch_size]
                records = generate_chunk(model, tokenizer, chunk, caps[medium], pad_id, stops)
                with out.open("a", encoding="utf-8") as handle:
                    for record in records:
                        record["study"] = "diagnostic_train"
                        record["adapter_id"] = config_id
                        record["step"] = name
                        record["condition"] = "continuous" if "lr" not in name else "lower_lr"
                        handle.write(json.dumps(record) + "\n")
        print(json.dumps({"evaluated": config_id, "step": name}), flush=True)
    model.train()
    model.config.use_cache = False


def main() -> None:
    import torch

    config_id = sys.argv[1]
    low_lr = "--low-lr" in sys.argv
    rows = json.loads((PREV / "raw/train" / f"{config_id}.json").read_text(encoding="utf-8"))
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    model, tokenizer, _load, _adapter = load_unsloth(REPOS["3b"], "bf16", CAP, True, SEED)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.train()
    model.config.use_cache = False
    reset_lora(model, torch)
    pad_id = int(tokenizer.pad_token_id)
    save_adapter(model, config_id, "step_0000")
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=2e-5, weight_decay=0.01)
    started = time.perf_counter()
    first = run_steps(model, optimizer, rows, pad_id, 0, 32, 2e-5)
    save_adapter(model, config_id, "step_0032")
    snapshot = None
    if low_lr:
        snapshot = {
            "weights": {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad},
            "optimizer": copy.deepcopy(optimizer.state_dict()),
        }
    second = run_steps(model, optimizer, rows, pad_id, 32, 64, 2e-5)
    save_adapter(model, config_id, "step_0064")
    third = run_steps(model, optimizer, rows, pad_id, 64, 128, 2e-5)
    save_adapter(model, config_id, "step_0128")
    names = ["step_0000", "step_0032", "step_0064", "step_0128"]
    low_losses = []
    if snapshot is not None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in snapshot["weights"]:
                    param.copy_(snapshot["weights"][name].to(param.device))
        optimizer.load_state_dict(snapshot["optimizer"])
        low_losses = run_steps(model, optimizer, rows, pad_id, 32, 64, 5e-6)
        save_adapter(model, config_id, "step_0064_lr5e-6")
        names.append("step_0064_lr5e-6")
    record = {
        "id": config_id,
        "optimizer": "one AdamW through step 128 at 2e-5",
        "low_lr": "restored step-32 moments, then 32 steps at 5e-6" if low_lr else None,
        "examples": len(rows),
        "loss_0_32": [round(first[0], 4), round(first[-1], 4)],
        "loss_32_64": [round(second[0], 4), round(second[-1], 4)],
        "loss_64_128": [round(third[0], 4), round(third[-1], 4)],
        "loss_low_lr": None if not low_losses else [round(low_losses[0], 4), round(low_losses[-1], 4)],
        "lora_b_norm": round(lora_b_norm(model), 6),
        "seconds": round(time.perf_counter() - started, 1),
    }
    log = EXP / "metrics/diagnostic_train.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    generate_saved(model, tokenizer, config_id, names)


if __name__ == "__main__":
    main()
