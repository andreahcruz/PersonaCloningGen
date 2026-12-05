"""Generate the two retrieval arms. The no-retrieval control is copied from EXP-20261121-007 seed 260."""
from __future__ import annotations

import gc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PROMPTS = EXP / "FROZEN_PROMPTS.jsonl"
OUT = EXP / "GENERATIONS.jsonl"
PRIOR = ROOT / "experiments/EXP-20261121-007-length-coherence/MATCHED_GENERATIONS.jsonl"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def done() -> set[tuple]:
    if not OUT.is_file():
        return set()
    return {(json.loads(line)["arm"], json.loads(line)["panel_index"]) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}


def copy_control() -> None:
    have = done()
    prior = [row for row in rows(PRIOR) if row["arm"] == "checkpoint_250" and row["seed"] == 260]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as handle:
        for row in prior:
            if ("none", row["panel_index"]) in have:
                continue
            record = {
                "arm": "none",
                "panel_index": row["panel_index"],
                "source_id": row["source_id"],
                "group_id": row["group_id"],
                "stratum": row["stratum"],
                "title": row["title"],
                "seed": 260,
                "retrieved_id": None,
                "instruction": row.get("instruction") or row.get("prompt"),
                "answer": row["answer"],
                "generated_token_ids": row["generated_token_ids"],
                "stop_reason": row["stop_reason"],
                "generated_tokens_including_stop": row["generated_tokens_including_stop"],
                "copied_from": "EXP-20261121-007-length-coherence seed 260 checkpoint_250",
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print("copied", row["panel_index"], flush=True)


def generate_one(model, tokenizer, instruction: str, seed: int) -> dict:
    import torch
    from transformers import set_seed
    from host_finetune.checkpoint250_pipeline import WINDOW
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    max_new = 2008
    if prompt_tokens + max_new > WINDOW:
        raise RuntimeError(f"prompt {prompt_tokens} exceeds the window")
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=max_new,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][input_ids.shape[1]:].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    stopping = stop_metadata(generated, model.generation_config.eos_token_id, max_new)
    return {"answer": answer, "prompt_tokens": prompt_tokens, "generated_token_ids": generated, "temperature": TEMPERATURE, "top_p": TOP_P, "repetition_penalty": REPETITION_PENALTY, "max_new_tokens": max_new, **stopping}


def main() -> None:
    copy_control()
    pending = [row for row in rows(PROMPTS) if (row["arm"], row["panel_index"]) not in done()]
    print("pending", len(pending), flush=True)
    if not pending:
        return
    from host_finetune.checkpoint250_pipeline import load_adapter
    model, tokenizer = load_adapter()
    try:
        with OUT.open("a", encoding="utf-8") as handle:
            for row in pending:
                generated = generate_one(model, tokenizer, row["instruction"], row["seed"])
                record = {key: row[key] for key in ("arm", "panel_index", "source_id", "group_id", "stratum", "title", "seed", "retrieved_id")}
                record["retrieved_title"] = row["retrieved_title"]
                record.update(generated)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(row["arm"], row["panel_index"], generated["stop_reason"], generated["generated_tokens_including_stop"], flush=True)
    finally:
        del model
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
