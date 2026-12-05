"""Batched inference throughput for the proxy models.

Stops a batch ladder when memory fails or generated tokens per second fall
below 70 percent of the best batch at that prompt length. Stops the context
ladder when a longer prompt is slower per generated token than one quarter of
the 512-token rate, or when it runs out of memory.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "config"))

from bench_train import REPOS, load_unsloth  # noqa: E402

OUT = EXP / "metrics/infer_bench.jsonl"


def prompts_for(length_name: str) -> list[list[int]]:
    payload = json.loads((EXP / "raw/bench_sequences.json").read_text(encoding="utf-8"))
    key = "bare" if length_name == "short" else "context"
    rows = [row for row in payload["sequences"][key] if row["medium"] == {"short": "x", "medium": "linkedin", "long": "blog"}[length_name]]
    rows = sorted(rows, key=lambda row: row["length"])
    chosen = rows[:16]
    return [row["input_ids"][: row["prompt_len"]] for row in chosen]


def pad(sequences: list[list[int]], pad_id: int):
    import torch

    width = max(len(seq) for seq in sequences)
    ids, mask = [], []
    for seq in sequences:
        gap = width - len(seq)
        ids.append([pad_id] * gap + seq)
        mask.append([0] * gap + [1] * len(seq))
    return torch.tensor(ids), torch.tensor(mask), width


def generate_once(model, tokens, mask, new_tokens: int):
    import torch

    torch.cuda.synchronize()
    started = time.perf_counter()
    output = model.generate(
        input_ids=tokens.to(model.device),
        attention_mask=mask.to(model.device),
        max_new_tokens=new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=int(tokens.flatten()[0].item()) if False else model.generation_config.pad_token_id,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    width = tokens.shape[1]
    produced = output.shape[1] - width
    return elapsed, produced, torch.cuda.max_memory_allocated() / (1024 ** 2)


def main() -> None:
    import torch
    from unsloth import FastLanguageModel

    model_key = sys.argv[1]
    precision = sys.argv[2]
    model, tokenizer, load_seconds, adapter_seconds = load_unsloth(REPOS[model_key], precision, 4096, False, 29804)
    FastLanguageModel.for_inference(model)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = int(tokenizer.pad_token_id)
    pad_id = int(tokenizer.pad_token_id)
    rows = []
    for length_name in ("short", "medium", "long"):
        sequences = prompts_for(length_name)
        best = 0.0
        for batch in (1, 2, 4, 8, 16):
            chunk = sequences[:batch]
            if len(chunk) < batch:
                break
            tokens, mask, width = pad(chunk, pad_id)
            torch.cuda.reset_peak_memory_stats()
            try:
                warmup, _produced, _alloc = generate_once(model, tokens, mask, 8)
                torch.cuda.reset_peak_memory_stats()
                prefill, _one, _alloc = generate_once(model, tokens, mask, 1)
                elapsed, produced, allocated = generate_once(model, tokens, mask, 48)
            except RuntimeError as exc:
                rows.append({
                    "model": model_key, "precision": precision, "length": length_name, "batch": batch,
                    "stable": False, "oom": "memory" in str(exc).lower(), "error": str(exc)[:300],
                })
                torch.cuda.empty_cache()
                break
            generated = produced * batch
            rate = generated / elapsed if elapsed else 0
            row = {
                "model": model_key,
                "precision": precision,
                "length": length_name,
                "batch": batch,
                "prompt_tokens": width,
                "new_tokens_per_row": produced,
                "warmup_seconds": round(warmup, 3),
                "prefill_seconds": round(prefill, 3),
                "generate_seconds": round(elapsed, 3),
                "generated_tokens_per_s": round(rate, 2),
                "decode_tokens_per_s": round(((produced - 1) * batch) / max(elapsed - prefill, 1e-6), 2),
                "peak_allocated_mib": round(allocated, 1),
                "stable": True,
                "load_seconds": round(load_seconds, 3),
                "adapter_init_seconds": round(adapter_seconds, 3),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            if rate > best:
                best = rate
            elif rate < best * 0.70:
                break
    # Context-limit probe: one request, 32 new tokens, increasing prompt length.
    base = prompts_for("long")[0]
    reference = None
    for cap in (512, 1024, 2048, 3072, 4096):
        seq = (base * ((cap // max(len(base), 1)) + 1))[:cap]
        tokens, mask, width = pad([seq], pad_id)
        torch.cuda.reset_peak_memory_stats()
        try:
            elapsed, produced, allocated = generate_once(model, tokens, mask, 32)
        except RuntimeError as exc:
            rows.append({
                "model": model_key, "precision": precision, "probe": "context", "prompt_tokens": cap,
                "stable": False, "oom": "memory" in str(exc).lower(), "error": str(exc)[:300],
            })
            print(json.dumps(rows[-1]), flush=True)
            break
        rate = produced / elapsed if elapsed else 0
        row = {
            "model": model_key, "precision": precision, "probe": "context", "prompt_tokens": width,
            "new_tokens": produced, "seconds": round(elapsed, 3), "generated_tokens_per_s": round(rate, 2),
            "peak_allocated_mib": round(allocated, 1), "stable": True,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        if reference is None and cap == 512:
            reference = rate
        elif reference and rate < reference * 0.25:
            row["stopped_reason"] = "throughput collapsed versus the 512-token prompt"
            break
    with OUT.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
