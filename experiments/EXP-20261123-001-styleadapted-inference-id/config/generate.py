"""Inference-only identifier diagnostic. Does not write adapter weights."""
from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

WINDOW = 8192
MAX_NEW = 2008
BOS = 128000
PREFIX = "Blog post written by [[Jason Lemkin]].\n"
TITLE_INSTRUCTION = "Write a blog post in the style of Jason Lemkin about: {title}"
IDENTIFIER_INSTRUCTION = "Write a blog post in the tone of [[Jason Lemkin]] about: {title}"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PRIOR = ROOT / "experiments/EXP-20261122-008-styleadapted-identifier/PAIRED_GENERATIONS.jsonl"
OUT = EXP / "GENERATIONS.jsonl"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PREFIX_ADAPTER = ROOT / "experiments/EXP-20261122-008-styleadapted-identifier/transfer"
NOPREFIX_ADAPTER = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/transfer"
EXPECTED = {
    "prefix": "6a26e68aad5382a73c6d94332f7a0441f0a08d2802e8d5846177c5252d195fcc",
    "noprefix": "0c441f6933b65a7397e0877c31513872ba389cb0854cd70eaf4803a8c9ec846f",
    "checkpoint_250": "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
}
PATHS = {"prefix": PREFIX_ADAPTER, "noprefix": NOPREFIX_ADAPTER, "checkpoint_250": CHECKPOINT}
COPY_ARMS = {
    "title_prompt": ("prefix", TITLE_INSTRUCTION),
    "noprefix_title": ("noprefix", TITLE_INSTRUCTION),
    "checkpoint_title": ("checkpoint_250", TITLE_INSTRUCTION),
}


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


def topics() -> list[dict]:
    rows = [row for row in read_jsonl(TOPICS) if row["stage"] == "development" and row["condition"] == "p0"]
    if len(rows) != 24:
        raise RuntimeError(f"expected 24 development topics, found {len(rows)}")
    return rows


def freeze() -> None:
    payload = {
        "title_instruction": TITLE_INSTRUCTION,
        "identifier_instruction": IDENTIFIER_INSTRUCTION,
        "continuation_prefix": PREFIX,
        "panel": "24 development p0 titles",
        "confirmation": "not_used",
        "final_test": "not_used",
    }
    path = EXP / "metrics" / "prompt_freeze.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise RuntimeError("frozen prompt strings differ from the file written before generation")
        return
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def copy_existing(panel: list[dict]) -> None:
    by_id = {row["prompt_id"]: row for row in panel}
    have = {(row.get("arm"), row.get("prompt_id")) for row in read_jsonl(OUT)}
    copied = {arm: 0 for arm in COPY_ARMS}
    with OUT.open("a", encoding="utf-8") as handle:
        for row in read_jsonl(PRIOR):
            topic = by_id.get(row.get("prompt_id"))
            if topic is None or row.get("stage") != "development":
                continue
            for arm, (source_arm, template) in COPY_ARMS.items():
                if row.get("arm") != source_arm or (arm, row["prompt_id"]) in have:
                    continue
                instruction = template.format(title=topic["title"])
                if row.get("instruction") != instruction or row.get("seed") != topic["seed"]:
                    continue
                if row.get("adapter_sha256") != EXPECTED[source_arm]:
                    continue
                copied_row = dict(row)
                copied_row["arm"] = arm
                copied_row["copied_from"] = "EXP-20261122-008"
                copied_row["prompt_form"] = "title_instruction"
                handle.write(json.dumps(copied_row, ensure_ascii=False) + "\n")
                copied[arm] += 1
    print("copied", copied, flush=True)


def complete_chat(model, tokenizer, instruction: str, seed: int) -> dict:
    import torch
    from transformers import set_seed
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    return _generate(model, tokenizer, encoded, seed, stop_metadata, torch, TEMPERATURE, TOP_P, REPETITION_PENALTY)


def complete_prefix(model, tokenizer, title: str, seed: int) -> dict:
    import torch
    from transformers import set_seed
    from host_finetune.compare_adapters import REPETITION_PENALTY, TEMPERATURE, TOP_P
    from host_finetune.generation_diagnostics import stop_metadata

    set_seed(seed)
    text = PREFIX + title + "\n"
    if not text.startswith(PREFIX):
        raise RuntimeError("continuation does not start with the training prefix")
    ids = [BOS, *tokenizer(text, add_special_tokens=False)["input_ids"]]
    encoded = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}
    return _generate(model, tokenizer, encoded, seed, stop_metadata, torch, TEMPERATURE, TOP_P, REPETITION_PENALTY)


def _generate(model, tokenizer, encoded, seed, stop_metadata, torch, temperature, top_p, repetition_penalty) -> dict:
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW > WINDOW:
        raise RuntimeError(f"prompt {prompt_tokens} plus {MAX_NEW} exceeds {WINDOW}")
    input_ids = encoded["input_ids"].to(model.device)
    attention = encoded.get("attention_mask")
    if attention is not None:
        attention = attention.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids, attention_mask=attention, max_new_tokens=MAX_NEW, do_sample=True,
            temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][prompt_tokens:].tolist()
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return {"answer": text, "prompt_tokens": prompt_tokens, **stop_metadata(new_tokens, model.generation_config.eos_token_id, MAX_NEW)}


def load(path: Path):
    import torch
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(path), max_seq_length=WINDOW, dtype=None, load_in_4bit=True, local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer, torch


def generate_arm(arm: str, model_key: str, panel: list[dict], mode: str) -> None:
    pending_ids = {topic["prompt_id"] for topic in panel}
    done = {row.get("prompt_id") for row in read_jsonl(OUT) if row.get("arm") == arm}
    pending = [topic for topic in panel if topic["prompt_id"] not in done]
    if not pending:
        print("skip", arm, flush=True)
        return
    if pending_ids != {topic["prompt_id"] for topic in panel}:
        raise RuntimeError("panel changed")
    digest = sha256_file(PATHS[model_key] / "adapter_model.safetensors")
    if digest != EXPECTED[model_key]:
        raise RuntimeError(f"{model_key} hash changed")
    model, tokenizer, torch = load(PATHS[model_key])
    with OUT.open("a", encoding="utf-8") as handle:
        for topic in pending:
            started = time.perf_counter()
            if mode == "chat":
                instruction = IDENTIFIER_INSTRUCTION.format(title=topic["title"])
                generated = complete_chat(model, tokenizer, instruction, topic["seed"])
                prompt_form = "identifier_instruction"
            else:
                instruction = PREFIX + topic["title"] + "\n"
                generated = complete_prefix(model, tokenizer, topic["title"], topic["seed"])
                prompt_form = "prefix_continuation"
            record = {
                "arm": arm, "condition": "p0", "stage": "development", "prompt_form": prompt_form,
                "prompt_id": topic["prompt_id"], "source_id": topic["id"], "group_id": topic["group_id"],
                "stratum": topic["stratum"], "title": topic["title"], "seed": topic["seed"],
                "instruction": instruction, "adapter_sha256": digest,
                "seconds": round(time.perf_counter() - started, 2), **generated,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(arm, topic["prompt_id"], record["seconds"], record.get("stop_reason"), flush=True)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    freeze()
    for key, path in PATHS.items():
        if sha256_file(path / "adapter_model.safetensors") != EXPECTED[key]:
            raise RuntimeError(f"{key} hash changed before generation")
    panel = topics()
    copy_existing(panel)
    generate_arm("identifier_instruction", "prefix", panel, "chat")
    generate_arm("prefix_continuation", "prefix", panel, "prefix")
    generate_arm("noprefix_identifier", "noprefix", panel, "chat")
    generate_arm("checkpoint_identifier", "checkpoint_250", panel, "chat")
    for key, path in PATHS.items():
        if sha256_file(path / "adapter_model.safetensors") != EXPECTED[key]:
            raise RuntimeError(f"{key} hash changed after generation")


if __name__ == "__main__":
    main()
