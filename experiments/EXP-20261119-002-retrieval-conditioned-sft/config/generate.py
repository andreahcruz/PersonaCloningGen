"""Generate P0, P1, and P2 for checkpoint 250 and the two new arms. Resumes."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WINDOW = 8192
SOURCE = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED_250 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
P0 = "Write a blog post in the style of Jason Lemkin about: {title}"
P1 = (
    "Write a blog post in the style of Jason Lemkin about: {title}\n\n"
    "Use only facts you are sure of. Do not invent numbers, names, links, or personal events."
)
OUT = EXP / "raw" / "generations.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt_for(topic: dict, condition: str, notes: dict) -> str:
    if condition == "p0":
        return P0.format(title=topic["title"])
    if condition == "p1":
        return P1.format(title=topic["title"])
    parts = [f"[{index}] {hit['text']}" for index, hit in enumerate(notes["hits"], start=1)]
    return P1.format(title=topic["title"]) + "\n\nNotes:\n" + "\n\n".join(parts)


def complete(model, tokenizer, instruction: str, seed: int, max_new_tokens: int) -> dict:
    import torch
    from transformers import set_seed
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + max_new_tokens > WINDOW:
        raise RuntimeError(f"prompt {prompt_tokens} plus budget exceeds {WINDOW}")
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=attention,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][prompt_tokens:].tolist()
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    meta = stop_metadata(new_tokens, model.generation_config.eos_token_id, max_new_tokens)
    return {"answer": text, "prompt_tokens": prompt_tokens, **meta}


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
    arms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["checkpoint_250", "arm_a", "arm_b"]
    conditions = sys.argv[3].split(",") if len(sys.argv) > 3 else ["p0", "p1", "p2"]
    paths = {
        "checkpoint_250": SOURCE,
        "arm_a": EXP / "snapshots" / "arm_a" / "step-60",
        "arm_b": EXP / "snapshots" / "arm_b" / "step-60",
    }
    topics = [row for row in read_jsonl(EXP / "FROZEN_EVALUATION_TOPICS.jsonl") if row["stage"] == stage]
    notes = {row["prompt_id"]: row for row in read_jsonl(EXP / "FROZEN_EVAL_NOTES.jsonl")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(row["arm"], row["prompt_id"], row["condition"]) for row in read_jsonl(OUT)}
    import gc
    import torch
    from unsloth import FastLanguageModel

    for arm in arms:
        pending = [(topic, condition) for topic in topics for condition in conditions if (arm, topic["prompt_id"], condition) not in done]
        if not pending:
            print("skip", arm, flush=True)
            continue
        path = paths[arm]
        digest = sha256_file(path / "adapter_model.safetensors")
        if arm == "checkpoint_250" and digest != EXPECTED_250:
            raise SystemExit("checkpoint 250 hash mismatch")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(path),
            max_seq_length=WINDOW,
            dtype=None,
            load_in_4bit=True,
            local_files_only=True,
        )
        FastLanguageModel.for_inference(model)
        with OUT.open("a", encoding="utf-8") as handle:
            for topic, condition in pending:
                instruction = prompt_for(topic, condition, notes[topic["prompt_id"]])
                started = time.perf_counter()
                generated = complete(model, tokenizer, instruction, topic["seed"], topic["max_new_tokens"])
                record = {
                    "arm": arm,
                    "condition": condition,
                    "stage": stage,
                    "prompt_id": topic["prompt_id"],
                    "source_id": topic["id"],
                    "stratum": topic["stratum"],
                    "title": topic["title"],
                    "seed": topic["seed"],
                    "instruction": instruction,
                    "adapter_sha256": digest,
                    "seconds": round(time.perf_counter() - started, 2),
                    **generated,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(stage, arm, condition, topic["prompt_id"], record["seconds"], flush=True)
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
