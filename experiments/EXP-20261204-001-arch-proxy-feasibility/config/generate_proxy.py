"""Generate the proxy panel for the base model and the short SFT adapter.

Resumable. One row is one model, training state, context configuration, and prompt.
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

from bench_train import load_unsloth  # noqa: E402

REPOS = {
    "1b": "unsloth/Llama-3.2-1B-Instruct",
    "3b": "unsloth/Llama-3.2-3B-Instruct",
}
MAX_NEW = {"x": 80, "linkedin": 256, "blog": 480}
BATCH = {"x": 8, "linkedin": 4, "blog": 2}
OUT = EXP / "raw/generations.jsonl"


def prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(token) for token in ids]


def done_keys() -> set[tuple]:
    if not OUT.is_file():
        return set()
    found = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found.add((row["model"], row["state"], row["request_id"], row["recipe"]))
    return found


def left_pad(sequences: list[list[int]], pad_id: int):
    import torch

    width = max(len(seq) for seq in sequences)
    ids, mask = [], []
    for seq in sequences:
        pad = width - len(seq)
        ids.append([pad_id] * pad + seq)
        mask.append([0] * pad + [1] * len(seq))
    return torch.tensor(ids), torch.tensor(mask), width


def generate_group(model, tokenizer, rows: list[dict], state: str, model_key: str) -> None:
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    model.eval()
    pad_id = int(tokenizer.pad_token_id)
    finished = done_keys()
    pending = [row for row in rows if (model_key, state, row["request_id"], row["recipe"]) not in finished]
    medium = rows[0]["medium"]
    batch_size = BATCH[medium]
    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        ids = [prompt_ids(tokenizer, row["messages"]) for row in chunk]
        tokens, mask, width = left_pad(ids, pad_id)
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            output = model.generate(
                input_ids=tokens.to(model.device),
                attention_mask=mask.to(model.device),
                max_new_tokens=MAX_NEW[medium],
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or len(chunk) == 1:
                raise
            torch.cuda.empty_cache()
            for row in chunk:
                generate_group(model, tokenizer, [row], state, model_key)
            return
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        for index, row in enumerate(chunk):
            new_ids = output[index, width:].tolist()
            if tokenizer.eos_token_id in new_ids:
                new_ids = new_ids[: new_ids.index(tokenizer.eos_token_id)]
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            record = {
                "model": model_key,
                "state": state,
                "request_id": row["request_id"],
                "kind": row["kind"],
                "medium": medium,
                "recipe": row["recipe"],
                "prompt_tokens": len(ids[index]),
                "new_tokens": len(new_ids),
                "hit_ceiling": len(new_ids) >= MAX_NEW[medium],
                "batch_seconds": round(elapsed, 3),
                "seconds": round(elapsed / len(chunk), 3),
                "batch_size": len(chunk),
                "text": text,
            }
            with OUT.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        print(json.dumps({"model": model_key, "state": state, "medium": medium, "n": len(chunk), "seconds": round(elapsed, 3)}), flush=True)


def main() -> None:
    model_key = sys.argv[1]
    precision = sys.argv[2]
    payload = json.loads((EXP / "raw/proxy_sft.json").read_text(encoding="utf-8"))
    eval_rows = [row for row in payload if row["split_role"] == "eval"]
    model, tokenizer, _load_seconds, _adapter_seconds = load_unsloth(
        REPOS[model_key], precision, 2048, True, 29804,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    by_medium = {medium: [row for row in eval_rows if row["medium"] == medium] for medium in ("x", "linkedin", "blog")}
    for medium, rows in by_medium.items():
        with model.disable_adapter():
            generate_group(model, tokenizer, rows, "base", model_key)
    adapter_root = EXP / "raw/adapters" / model_key
    trained = sorted(path for path in adapter_root.glob("step_*") if path.name != "step_0000" and (path / "adapter_config.json").is_file())
    if not trained:
        raise SystemExit(f"missing trained adapter under {adapter_root}")
    adapter = trained[-1]
    model.load_adapter(str(adapter), adapter_name="proxy")
    model.set_adapter("proxy")
    for medium, rows in by_medium.items():
        generate_group(model, tokenizer, rows, "sft", model_key)


if __name__ == "__main__":
    main()
