"""Train the 96 adapters in one loaded 3B model, then generate round 1.

Each adapter starts from the same LoRA draw. Optimizer state is not stored:
96 AdamW states do not fit in the free disk. The saved weights are the
resumable training state, and a later round starts a new optimizer from them.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/EXP-20261204-001-arch-proxy-feasibility/config"))

from bench_train import REPOS, collate, load_unsloth  # noqa: E402

SEED = 29805
STEPS = 32
BATCH = 2
CAP = 2048
STATUS = EXP / "metrics/status.json"


def status(**kwargs) -> None:
    current = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.is_file() else {}
    current.update(kwargs)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(current, indent=2), encoding="utf-8")


def reset_lora(model, torch) -> None:
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    count = 0
    for module in model.modules():
        if hasattr(module, "lora_A"):
            module.reset_lora_parameters("default", True)
            count += 1
    model.zero_grad(set_to_none=True)
    return count


def lora_b_norm(model) -> float:
    total = 0.0
    for name, param in model.named_parameters():
        if "lora_B" in name and param.requires_grad:
            total += float(param.detach().float().norm().item())
    return total


def train_all(model, tokenizer) -> None:
    import torch

    model.train()
    model.config.use_cache = False
    pad_id = int(tokenizer.pad_token_id)
    matrix = json.loads((EXP / "config/matrix.json").read_text(encoding="utf-8"))
    log_path = EXP / "metrics/train_log.jsonl"
    done = set()
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    started = time.perf_counter()
    for index, config in enumerate(matrix, start=1):
        if config["id"] in done:
            continue
        rows = json.loads((EXP / "raw/train" / f"{config['id']}.json").read_text(encoding="utf-8"))
        reset_lora(model, torch)
        optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=2e-5, weight_decay=0.01)
        losses = []
        supervised = 0
        step_started = time.perf_counter()
        cursor = 0
        for step in range(STEPS):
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
                supervised += int(batch["supervised"])
                del outputs
            torch.nn.utils.clip_grad_norm_((param for param in model.parameters() if param.requires_grad), 0.3)
            optimizer.step()
            losses.append(step_loss)
        destination = EXP / "raw/adapters" / config["id"] / "step_0032"
        destination.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(destination)
        record = {
            "id": config["id"],
            "steps": STEPS,
            "physical_batch": 1,
            "gradient_accumulation": 2,
            "examples": len(rows),
            "supervised_tokens": supervised,
            "loss_first": None if not losses else round(losses[0], 4),
            "loss_last": None if not losses else round(losses[-1], 4),
            "lora_b_norm": round(lora_b_norm(model), 6),
            "seconds": round(time.perf_counter() - step_started, 2),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        del optimizer
        import gc
        from unsloth_zoo.gradient_checkpointing import reset_unsloth_gradient_checkpointing_buffers
        reset_unsloth_gradient_checkpointing_buffers()
        gc.collect()
        torch.cuda.empty_cache()
        elapsed = time.perf_counter() - started
        remaining = len(matrix) - index
        print(json.dumps(record), flush=True)
        status(
            stage="round1_train",
            completed_configs=index,
            remaining_configs=remaining,
            elapsed_seconds=round(elapsed, 1),
            last_train_seconds=record["seconds"],
            projected_remaining_seconds=round(record["seconds"] * remaining, 1),
        )


def repeated(token_ids: list[int]) -> bool:
    if len(token_ids) < 24:
        return False
    window = token_ids[-48:]
    counts = {}
    for index in range(len(window) - 7):
        gram = tuple(window[index:index + 8])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= 3:
            return True
    return False


def generate_all(model, tokenizer) -> None:
    import torch
    from unsloth import FastLanguageModel
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict

    FastLanguageModel.for_inference(model)
    caps = json.loads((EXP / "metrics/generation_config.json").read_text(encoding="utf-8"))
    matrix = json.loads((EXP / "config/matrix.json").read_text(encoding="utf-8"))
    out_path = EXP / "raw/generations.jsonl"
    done = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["config_id"], row["prompt_id"]))
    pad_id = int(tokenizer.pad_token_id)
    stops = [int(tokenizer.eos_token_id)]
    for index, config in enumerate(matrix, start=1):
        prompts = json.loads((EXP / "raw/eval_round1" / f"{config['id']}.json").read_text(encoding="utf-8"))
        pending = [row for row in prompts if (config["id"], row["id"]) not in done]
        if not pending:
            continue
        state = load_file(EXP / "raw/adapters" / config["id"] / "step_0032" / "adapter_model.safetensors")
        set_peft_model_state_dict(model, state)
        by_medium = {}
        for row in pending:
            by_medium.setdefault(row["medium"], []).append(row)
        for medium, group in by_medium.items():
            batch_size = {"x": 8, "linkedin": 4, "blog": 2}[medium]
            for start in range(0, len(group), batch_size):
                chunk = group[start:start + batch_size]
                try:
                    records = generate_chunk(model, tokenizer, chunk, caps[medium], pad_id, stops)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    records = []
                    for row in chunk:
                        records.extend(generate_chunk(model, tokenizer, [row], caps[medium], pad_id, stops))
                with out_path.open("a", encoding="utf-8") as handle:
                    for record in records:
                        record["config_id"] = config["id"]
                        handle.write(json.dumps(record) + "\n")
        status(stage="round1_generate", completed_configs=index, remaining_configs=len(matrix) - index)
        print(json.dumps({"generated": config["id"], "pending": len(pending)}), flush=True)


def generate_chunk(model, tokenizer, chunk, cap, pad_id, stops) -> list[dict]:
    import torch

    width = max(len(row["input_ids"]) for row in chunk)
    input_rows = []
    mask_rows = []
    for row in chunk:
        pad = width - len(row["input_ids"])
        input_rows.append([pad_id] * pad + row["input_ids"])
        mask_rows.append([0] * pad + [1] * len(row["input_ids"]))
    inputs = torch.tensor(input_rows, device=model.device)
    mask = torch.tensor(mask_rows, device=model.device)
    started = time.perf_counter()
    generated = model.generate(
        input_ids=inputs,
        attention_mask=mask,
        max_new_tokens=cap,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad_id,
        eos_token_id=stops,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    records = []
    for row, sequence in zip(chunk, generated):
        new_ids = sequence[width:].tolist()
        if pad_id in new_ids:
            new_ids = new_ids[:new_ids.index(pad_id)]
        hit_eos = any(token in stops for token in new_ids)
        if hit_eos:
            for stop in stops:
                if stop in new_ids:
                    new_ids = new_ids[:new_ids.index(stop)]
                    break
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        if not text:
            outcome = "empty"
        elif hit_eos and repeated(new_ids):
            outcome = "eos"
        elif hit_eos:
            outcome = "eos"
        elif repeated(new_ids):
            outcome = "repetition"
        elif len(new_ids) >= cap - 1:
            outcome = "token_cap"
        else:
            outcome = "stopped"
        records.append({
            "prompt_id": row["id"],
            "medium": row["medium"],
            "request": row["request"],
            "prompt_tokens": len(row["input_ids"]),
            "new_tokens": len(new_ids),
            "outcome": outcome,
            "seconds": round(elapsed / len(chunk), 3),
            "text": text,
        })
    return records


def main() -> None:
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    model, tokenizer, load_seconds, _adapter = load_unsloth(REPOS["3b"], "bf16", CAP, True, SEED)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    status(stage="model_loaded", load_seconds=round(load_seconds, 2), started_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if "--generate-only" not in sys.argv:
        train_all(model, tokenizer)
    generate_all(model, tokenizer)
    status(stage="round1_generate_done")


if __name__ == "__main__":
    main()
