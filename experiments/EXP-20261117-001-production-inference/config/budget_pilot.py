"""Development budget check for checkpoint 250.

Questions 005-008 only. The first four development questions and the frozen
October topics are not used. Historical ceilings stay available as the
comparison arm. Corpus p90 body lengths are the longer ceilings.
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEV = ROOT / "experiments/EXP-20261108-003-gold-exposure-review/raw/development_questions.jsonl"
GOLD = ROOT / "data/openai_ft/lemkin_gold_eval.jsonl"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
EXPECTED = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
PINNED_NAME = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
WINDOW = 4096
PROMPTS = {
    "blog": "Write a blog post in the style of Jason Lemkin about: {topic}",
    "linkedin": "Write a LinkedIn post in the style of Jason Lemkin about: {topic}",
    "x": "Write an X post in the style of Jason Lemkin about: {topic}",
}
BUDGETS = {
    "october": {"blog": 768, "linkedin": 320, "x": 160},
    "corpus_p90": {"blog": 2008, "linkedin": 551, "x": 91},
    # Measured combination: blog and LinkedIn use the corpus ceilings;
    # X keeps 160 because 91 cut posts off mid-sentence.
    "production": {"blog": 2008, "linkedin": 551, "x": 160},
}
IDS = {"dev_candidate_005", "dev_candidate_006", "dev_candidate_007", "dev_candidate_008"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    started = time.perf_counter()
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
    generated = output[0][input_ids.shape[1]:].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    stopping = stop_metadata(generated, model.generation_config.eos_token_id, max_new_tokens)
    return {
        "answer": answer,
        "prompt_tokens": prompt_tokens,
        "seconds": round(time.perf_counter() - started, 3),
        **stopping,
    }


def main() -> None:
    from unsloth import FastLanguageModel

    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise RuntimeError("checkpoint 250 changed")
    gold = {json.loads(line)["topic"] for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()}
    questions = [
        json.loads(line)
        for line in DEV.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["id"] in IDS
    ]
    if len(questions) != 4 or any(row["question"] in gold for row in questions):
        raise RuntimeError("development question set is not the locked 005-008 slice")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(CHECKPOINT),
        max_seq_length=WINDOW,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    if not getattr(model, "peft_config", None):
        raise RuntimeError("checkpoint 250 adapter was not loaded")
    loaded = str(CHECKPOINT)
    out = EXP / "raw/budget_pilot.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = out.read_text(encoding="utf-8").count("\n") if out.is_file() else 0
    plan = []
    for topic_index, row in enumerate(questions):
        for medium_index, medium in enumerate(("blog", "linkedin", "x")):
            for preset_index, preset in enumerate(("october", "corpus_p90")):
                plan.append((topic_index, medium_index, preset_index, medium, preset, row))
    try:
        for index, (topic_index, medium_index, preset_index, medium, preset, row) in enumerate(plan):
            if index < done:
                continue
            instruction = PROMPTS[medium].format(topic=row["question"])
            seed = 7100 + topic_index * 20 + medium_index * 2 + preset_index
            result = complete(model, tokenizer, instruction, seed, BUDGETS[preset][medium])
            record = {
                "arm": "checkpoint_250",
                "preset": preset,
                "id": row["id"],
                "medium": medium,
                "topic": row["question"],
                "instruction": instruction,
                "max_new_tokens": BUDGETS[preset][medium],
                "retrieval": False,
                "backend": "checkpoint_250_adapter",
                "loaded_name": loaded,
                "seed": seed,
                **result,
            }
            with out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(preset, row["id"], medium, result["stop_reason"], result["seconds"], flush=True)
    finally:
        del model
        gc.collect()
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED:
        raise RuntimeError("checkpoint 250 changed during generation")


if __name__ == "__main__":
    main()
