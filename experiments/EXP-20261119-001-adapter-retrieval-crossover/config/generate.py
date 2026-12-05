"""Sequential inference. Resumes from raw/generations.jsonl. Does not train."""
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
        raise RuntimeError(f"prompt {prompt_tokens} plus budget {max_new_tokens} exceeds {WINDOW}")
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
BASE = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
ARMS = {
    "base": None,
    "checkpoint_250": ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250",
    "seed_43": ROOT / "experiments/EXP-20261118-003-seed-reproduction/adapter/checkpoint-250",
    "blog_215": ROOT / "experiments/EXP-20261118-001-controlled-blog-sft/adapter/checkpoint-215",
}
EXPECTED = {
    "checkpoint_250": "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
    "seed_43": "2ebfacc4cf1d9e679882db28b47b9f7223761b38f05bf3e70f16308d95f2a7fd",
    "blog_215": "2f1fa7001d63e3a13affcc1150201572a04209c2a2feaa48cd0dd9d6b8869702",
}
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


def evidence_block(row: dict, evidence: dict) -> str:
    parts = [f"[{index}] {hit['text']}" for index, hit in enumerate(evidence.get("hits") or [], start=1)]
    return (
        row["instruction"]
        + "\n\nUse the notes below only when they support a fact. Do not copy long passages. "
        + "If a number, name, or link is not in the notes or the topic, leave it out.\n\nNotes:\n"
        + "\n\n".join(parts)
    )


def style_block(row: dict, exemplars: list[dict]) -> str:
    parts = [f"[{index}] {item['text']}" for index, item in enumerate(exemplars, start=1)]
    return (
        row["instruction"]
        + "\n\nThe passages below are examples of the author's voice. Match the rhythm and framing. "
        + "Do not copy them, and do not treat them as facts about this topic.\n\nExamples:\n"
        + "\n\n".join(parts)
    )


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "screen"
    arms = sys.argv[2].split(",") if len(sys.argv) > 2 else list(ARMS)
    conditions = sys.argv[3].split(",") if len(sys.argv) > 3 else ["off", "dense"]
    topic_file = EXP / ("FROZEN_SCREENING_TOPICS.jsonl" if stage == "screen" else "FROZEN_CONFIRMATION_TOPICS.jsonl")
    topics = read_jsonl(topic_file)
    evidence = {row["prompt_id"]: row for row in read_jsonl(EXP / "FROZEN_RETRIEVAL_EVIDENCE.jsonl")}
    style_path = EXP / "FROZEN_STYLE_EXEMPLARS.json"
    exemplars = json.loads(style_path.read_text(encoding="utf-8")) if style_path.is_file() else []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(row["arm"], row["prompt_id"], row["condition"]) for row in read_jsonl(OUT)}
    import gc
    import torch
    from unsloth import FastLanguageModel

    for arm in arms:
        pending = []
        for topic in topics:
            for condition in conditions:
                if (arm, topic["prompt_id"], condition) not in done:
                    pending.append((topic, condition))
        if not pending:
            print("skip", arm, flush=True)
            continue
        path = ARMS[arm]
        digest = sha256_file(path / "adapter_model.safetensors") if path else "base"
        if arm in EXPECTED and digest != EXPECTED[arm]:
            raise SystemExit(f"hash mismatch {arm} {digest}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(path) if path else BASE,
            max_seq_length=WINDOW,
            dtype=None,
            load_in_4bit=True,
            local_files_only=path is not None,
        )
        FastLanguageModel.for_inference(model)
        with OUT.open("a", encoding="utf-8") as handle:
            for topic, condition in pending:
                if condition == "off":
                    instruction = topic["instruction"]
                elif condition == "style":
                    instruction = style_block(topic, exemplars)
                else:
                    instruction = evidence_block(topic, evidence[topic["prompt_id"]])
                started = time.perf_counter()
                generated = complete(model, tokenizer, instruction, topic["seed"], topic["max_new_tokens"])
                record = {
                    "arm": arm,
                    "condition": condition,
                    "stage": stage,
                    "prompt_id": topic["prompt_id"],
                    "source_id": topic["id"],
                    "group_id": topic["group_id"],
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
