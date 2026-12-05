"""Continue one saved adapter with a new AdamW.

Used to separate an optimizer restart from the step count. The overnight
step_0032 weights are loaded and not modified in their original directory.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import unsloth  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PREV = ROOT / "experiments/EXP-20261204-002-arch-search"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PREV / "config"))
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from bench_train import REPOS, collate, load_unsloth  # noqa: E402
from train_search import generate_chunk  # noqa: E402

SEED = 29805


def train_branch(model, rows, pad_id, steps: int, lr: float) -> list[float]:
    import torch

    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=lr, weight_decay=0.01)
    losses = []
    cursor = 0
    for _step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _micro in range(2):
            chunk = [rows[cursor % len(rows)]]
            cursor += 1
            batch = collate(chunk, pad_id, 2048)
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
    del optimizer
    return losses


def main() -> None:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    config_id = sys.argv[1]
    rows = json.loads((PREV / "raw/train" / f"{config_id}.json").read_text(encoding="utf-8"))
    source = PREV / "raw/adapters" / config_id / "step_0032" / "adapter_model.safetensors"
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    model, tokenizer, _load, _adapter = load_unsloth(REPOS["3b"], "bf16", 2048, True, SEED)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.train()
    model.config.use_cache = False
    pad_id = int(tokenizer.pad_token_id)
    prompts = [row for row in json.loads((PREV / "raw/eval_round1" / f"{config_id}.json").read_text(encoding="utf-8")) if row["medium"] == "blog"]
    caps = json.loads((PREV / "metrics/generation_config.json").read_text(encoding="utf-8"))
    log = []
    for steps, lr, name in ((32, 2e-5, "restart_lr2e-5_plus32"), (96, 5e-6, "restart_lr5e-6_plus96")):
        state = load_file(source)
        set_peft_model_state_dict(model, state)
        started = time.perf_counter()
        losses = train_branch(model, rows, pad_id, steps, lr)
        destination = EXP / "raw/adapters" / config_id / name
        destination.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(destination)
        log.append({"id": config_id, "from": "overnight step_0032", "lr": lr, "steps": steps, "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4), "seconds": round(time.perf_counter() - started, 1), "dest": name})
        print(json.dumps(log[-1]), flush=True)
    FastLanguageModel.for_inference(model)
    stops = [int(tokenizer.eos_token_id)]
    out = EXP / "raw/diagnostic_generations.jsonl"
    for row in log:
        state = load_file(EXP / "raw/adapters" / config_id / row["dest"] / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        records = []
        for start in range(0, len(prompts), 2):
            records.extend(generate_chunk(model, tokenizer, prompts[start:start + 2], caps["blog"], pad_id, stops))
        with out.open("a", encoding="utf-8") as handle:
            for record in records:
                record["study"] = "diagnostic_train"
                record["adapter_id"] = config_id
                record["step"] = row["dest"]
                record["condition"] = "restart"
                handle.write(json.dumps(record) + "\n")
        print(json.dumps({"evaluated": row["dest"], "tokens": [record["new_tokens"] for record in records], "outcomes": [record["outcome"] for record in records]}), flush=True)
    with (EXP / "metrics/diagnostic_train.jsonl").open("a", encoding="utf-8") as handle:
        for row in log:
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
