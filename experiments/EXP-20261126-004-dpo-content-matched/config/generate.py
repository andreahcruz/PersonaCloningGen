"""Development generations for the content-matched adapter. Confirmation rows are never read."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261126-002-dpo-reproducibility"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
DPO = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter"
EXPECTED_CHECKPOINT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_DPO = "bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025"
EXPECTED_TOPICS = "f032f58e84205c2e564f9fb058a2312d9c3a8a84105709816dc0c845328c3d46"
MAX_NEW = 2008
WINDOW = 8192


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dir_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def topics() -> list[dict]:
    rows = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") == "confirmation":
            continue
        if row.get("stage") == "development" and row.get("condition") == "p0":
            rows.append(row)
    if len(rows) != 24:
        raise SystemExit(f"expected 24 development titles, found {len(rows)}")
    return rows


def done(path: Path) -> set[tuple[str, str]]:
    found = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                found.add((row["arm"], row["prompt_id"]))
    return found


def copy_prior(chosen: list[dict], out: Path, finished: set[tuple[str, str]]) -> None:
    by_id = {row["prompt_id"]: row for row in chosen}
    source = PRIOR / "raw" / "generations.jsonl"
    wanted = {
        "checkpoint_250": "checkpoint_250",
        "original_dpo": "original_dpo",
        "seed_299_step24": "replay_step24",
        "seed_299_step12": "replay_step12",
    }
    with out.open("a", encoding="utf-8") as handle:
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            arm = wanted.get(row.get("arm"))
            topic = by_id.get(row.get("prompt_id"))
            if arm is None or topic is None or (arm, topic["prompt_id"]) in finished:
                continue
            rebuilt = f"Write a blog post in the style of Jason Lemkin about: {topic['title']}"
            if int(row.get("seed")) != int(topic["seed"]) or topic["instruction"] != rebuilt:
                raise SystemExit(f"reuse mismatch {row.get('arm')} {row.get('prompt_id')}")
            record = {
                "arm": arm,
                "prompt_id": topic["prompt_id"],
                "source_id": topic["id"],
                "group_id": topic["group_id"],
                "stratum": topic["stratum"],
                "seed": topic["seed"],
                "title": topic["title"],
                "prompt_form": "stored_development_instruction_chat",
                "reused_from": "experiments/EXP-20261126-002-dpo-reproducibility/raw/generations.jsonl",
                "reused_arm": row["arm"],
                "answer": row["answer"],
                "instruction": topic["instruction"],
                "generated_tokens": row.get("generated_tokens"),
                "hit_max_new_tokens": row.get("hit_max_new_tokens"),
                "stop_reason": row.get("stop_reason"),
                "latency_seconds": row.get("latency_seconds"),
                "incomplete": False,
                "error": None,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            finished.add((arm, topic["prompt_id"]))
    print("reused", {arm: sum(1 for item in finished if item[0] == arm) for arm in wanted.values()}, flush=True)


def load_model(adapter: Path):
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    return tokenizer, model


def generate_one(model, tokenizer, topic: dict) -> dict:
    torch.manual_seed(int(topic["seed"]))
    instruction = topic["instruction"]
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW > WINDOW:
        raise RuntimeError("prompt exceeds the window")
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = output[0, prompt_tokens:].tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    hit_cap = len(new_ids) >= MAX_NEW
    hit_eos = bool(new_ids) and new_ids[-1] == tokenizer.eos_token_id
    if not new_ids:
        stop = "empty"
    elif hit_cap and hit_eos:
        stop = "token_cap_and_eos"
    elif hit_cap:
        stop = "token_cap"
    elif hit_eos:
        stop = "eos"
    else:
        stop = "other"
    return {
        "answer": text, "instruction": instruction, "prompt_tokens": prompt_tokens,
        "generated_tokens": len(new_ids), "hit_max_new_tokens": hit_cap, "hit_eos": hit_eos,
        "stop_reason": stop, "latency_seconds": round(time.perf_counter() - started, 3),
        "incomplete": text == "", "error": None,
    }


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    if sha256_file(CHECKPOINT / "adapter_model.safetensors") != EXPECTED_CHECKPOINT:
        raise SystemExit("checkpoint 250 changed")
    if dir_hash(DPO) != EXPECTED_DPO:
        raise SystemExit("original DPO adapter changed")
    if sha256_file(TOPICS) != EXPECTED_TOPICS:
        raise SystemExit("topic file changed")
    chosen = topics()
    out = EXP / "raw" / "generations.jsonl"
    finished = done(out)
    if not any(arm == "checkpoint_250" for arm, _ in finished):
        copy_prior(chosen, out, finished)
        finished = done(out)
    jobs = [
        ("content_step12", EXP / "raw/step_12/adapter"),
        ("content_step24", EXP / "raw/step_24/adapter"),
    ]
    for arm, adapter in jobs:
        if not adapter.is_dir():
            raise SystemExit(f"missing adapter {adapter}")
        pending = [topic for topic in chosen if (arm, topic["prompt_id"]) not in finished]
        if not pending:
            print(arm, "complete", flush=True)
            continue
        digest = dir_hash(adapter)
        tokenizer, model = load_model(adapter)
        with out.open("a", encoding="utf-8") as handle:
            for topic in pending:
                try:
                    row = generate_one(model, tokenizer, topic)
                except RuntimeError as exc:
                    row = {
                        "answer": "", "instruction": topic["instruction"], "prompt_tokens": None,
                        "generated_tokens": 0, "hit_max_new_tokens": False, "hit_eos": False,
                        "stop_reason": "error", "latency_seconds": None, "incomplete": True, "error": str(exc),
                    }
                record = {
                    "arm": arm, "prompt_id": topic["prompt_id"], "source_id": topic["id"],
                    "group_id": topic["group_id"], "stratum": topic["stratum"], "seed": topic["seed"],
                    "title": topic["title"], "prompt_form": "stored_development_instruction_chat",
                    "adapter_sha256": digest, **row,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, topic["prompt_id"], row["stop_reason"], row["generated_tokens"], len((row["answer"] or "").split()), flush=True)
        del model
        torch.cuda.empty_cache()
    print("generations", sum(1 for line in out.read_text(encoding="utf-8").splitlines() if line.strip()), flush=True)


if __name__ == "__main__":
    main()
