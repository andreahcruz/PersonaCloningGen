"""Train the short mixed-context proxy adapters.

The 1B and 3B runs read the same tokenized rows in the same order.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "config"))
sys.path.insert(0, str(ROOT))

from bench_train import collate, load_unsloth  # noqa: E402

CAP = 2048


def tokenize_rows(tokenizer, rows: list[dict]) -> list[dict]:
    encoded_rows = []
    for row in rows:
        messages = list(row["messages"]) + [{"role": "assistant", "content": row["output"]}]
        prompt = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True, return_dict=True)
        full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=True)
        prompt_ids = prompt["input_ids"]
        full_ids = full["input_ids"]
        if prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]
            full_ids = full_ids[0]
        prompt_ids = [int(token) for token in prompt_ids]
        full_ids = [int(token) for token in full_ids]
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise SystemExit(f"prompt is not a prefix for {row['id']} {row['recipe']}")
        if len(full_ids) > CAP:
            continue
        encoded_rows.append({
            "id": row["id"],
            "medium": row["medium"],
            "recipe": row["recipe"],
            "input_ids": full_ids,
            "prompt_len": len(prompt_ids),
            "length": len(full_ids),
        })
    return encoded_rows


def ordered(rows: list[dict], batch: int) -> list[dict]:
    """Round-robin medium batches so a short run sees blog, LinkedIn, and X.

    A plain medium sort would spend the first 32 batch-2 steps on X and the
    start of LinkedIn and would never update on a blog example.
    """
    bins = {medium: [row for row in rows if row["medium"] == medium] for medium in ("x", "linkedin", "blog")}
    mixed = []
    while any(len(bin_rows) >= batch for bin_rows in bins.values()):
        for medium in ("x", "linkedin", "blog"):
            if len(bins[medium]) >= batch:
                mixed.extend(bins[medium][:batch])
                del bins[medium][:batch]
    return mixed


def main() -> None:
    import torch

    model_key = sys.argv[1]
    precision = sys.argv[2]
    batch = int(sys.argv[3])
    accum = int(sys.argv[4])
    grad_checkpoint = bool(int(sys.argv[5]))
    steps = int(sys.argv[6])
    payload = json.loads((EXP / "raw/proxy_sft.json").read_text(encoding="utf-8"))
    train_rows = [
        row for row in payload
        if row["split_role"] == "train" and row.get("lightrag_ready", True)
    ]
    missing = [row["id"] for row in payload if row["split_role"] == "train" and not row.get("lightrag_ready", True)]
    if missing and "--allow-missing-lightrag" not in sys.argv:
        raise SystemExit(f"{len(missing)} training rows are missing LightRAG; pass --lightrag to prepare or --allow-missing-lightrag")
    model, tokenizer, load_seconds, adapter_seconds = load_unsloth(
        {"1b": "unsloth/Llama-3.2-1B-Instruct", "3b": "unsloth/Llama-3.2-3B-Instruct"}[model_key],
        precision, CAP, grad_checkpoint, 29804,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = ordered(tokenize_rows(tokenizer, train_rows), batch)
    if len(encoded) < batch * accum:
        raise SystemExit("not enough training rows")
    seen = [row["medium"] for row in encoded[: steps * batch * accum]]
    print(json.dumps({"encoded": len(encoded), "first_window": seen.count("x"), "linkedin": seen.count("linkedin"), "blog": seen.count("blog")}), flush=True)
    destination = EXP / "raw/adapters" / model_key
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination / "step_0000")
    initial = {name: param.detach().float().norm().item() for name, param in model.named_parameters() if param.requires_grad}
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01)
    log_path = EXP / "metrics" / f"proxy_train_{model_key}.jsonl"
    cursor = 0
    started = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        supervised = 0
        loss_value = 0.0
        step_started = time.perf_counter()
        for _micro in range(accum):
            chunk = [encoded[(cursor + offset) % len(encoded)] for offset in range(batch)]
            cursor += batch
            batch_tensors = collate(chunk, int(tokenizer.pad_token_id), CAP)
            ids = batch_tensors["input_ids"].to(model.device)
            mask = batch_tensors["attention_mask"].to(model.device)
            labels = batch_tensors["labels"].to(model.device)
            outputs = model(input_ids=ids, attention_mask=mask, labels=labels)
            (outputs.loss / accum).backward()
            loss_value += float(outputs.loss.detach())
            supervised += batch_tensors["supervised"]
            del outputs, ids, mask, labels
        torch.nn.utils.clip_grad_norm_(params, 0.3)
        optimizer.step()
        record = {
            "model": model_key,
            "step": step,
            "loss": round(loss_value / accum, 4),
            "supervised_tokens": supervised,
            "seconds": round(time.perf_counter() - step_started, 3),
            "examples_seen": cursor,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if step in {steps // 2, steps}:
            model.save_pretrained(destination / f"step_{step:04d}")
    final = {name: param.detach().float().norm().item() for name, param in model.named_parameters() if param.requires_grad}
    changed = sum(1 for name in initial if abs(final[name] - initial[name]) > 1e-6)
    summary = {
        "model": model_key,
        "precision": precision,
        "batch": batch,
        "accum": accum,
        "grad_checkpoint": grad_checkpoint,
        "steps": steps,
        "rows": len(encoded),
        "load_seconds": round(load_seconds, 3),
        "adapter_init_seconds": round(adapter_seconds, 3),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "trainable_tensors": len(initial),
        "tensors_changed": changed,
        "missing_lightrag_rows": len(missing),
    }
    (EXP / "metrics" / f"proxy_train_{model_key}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    if changed < len(initial) // 2:
        raise SystemExit("adapter norms barely changed")


if __name__ == "__main__":
    main()
