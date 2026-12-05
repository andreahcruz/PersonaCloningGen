"""One confirmation pass: base, checkpoint 250, and the original 12-pair DPO adapter.

Settings are the locked contract. A finished cell is not regenerated.
"""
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


def verify() -> dict:
    checkpoint = sha256_file(CHECKPOINT / "adapter_model.safetensors")
    dpo = dir_hash(DPO)
    topics = sha256_file(TOPICS)
    if checkpoint != EXPECTED_CHECKPOINT:
        raise SystemExit(f"checkpoint 250 hash changed: {checkpoint}")
    if dpo != EXPECTED_DPO:
        raise SystemExit(f"DPO directory hash changed: {dpo}")
    if topics != EXPECTED_TOPICS:
        raise SystemExit(f"topic file hash changed: {topics}")
    if PINNED.name != "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec" or not PINNED.is_dir():
        raise SystemExit(f"pinned base snapshot missing: {PINNED}")
    return {
        "pinned_base_snapshot": str(PINNED),
        "checkpoint_250_safetensors_sha256": checkpoint,
        "dpo_directory_sha256": dpo,
        "topics_sha256": topics,
        "retrieval": "off",
        "persona": "off",
        "format_spec": "off",
        "lightrag": "off",
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
        "max_new_tokens": MAX_NEW,
        "do_sample": True,
    }


def load_model(adapter: Path | None):
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    return tokenizer, model


def topics() -> list[dict]:
    rows = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("stage") == "confirmation" and row.get("condition") == "p0":
                rows.append(row)
    counts = {}
    for row in rows:
        counts[row.get("stratum")] = counts.get(row.get("stratum"), 0) + 1
    if len(rows) != 24 or counts.get("conventional") != 12 or counts.get("dear_saastr") != 12:
        raise SystemExit(f"confirmation panel is not 12 plus 12: {len(rows)} {counts}")
    return rows


def done(path: Path) -> set[tuple[str, str]]:
    found = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                found.add((row["arm"], row["prompt_id"]))
    return found


def generate_one(model, tokenizer, topic: dict) -> dict:
    seed = int(topic["seed"])
    torch.manual_seed(seed)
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
    latency = time.perf_counter() - started
    generated = int(output.shape[1] - prompt_tokens)
    text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
    return {
        "answer": text,
        "instruction": instruction,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated,
        "hit_max_new_tokens": generated >= MAX_NEW,
        "latency_seconds": round(latency, 3),
        "incomplete": text == "",
    }


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    identity = verify()
    chosen = topics()
    out = EXP / "raw" / "generations.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    (EXP / "metrics").mkdir(exist_ok=True)
    (EXP / "metrics" / "model_manifest.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    finished = done(out)
    arms = (
        ("base", None),
        ("checkpoint_250", CHECKPOINT),
        ("dpo", DPO),
    )
    for arm, adapter in arms:
        pending = [topic for topic in chosen if (arm, topic["prompt_id"]) not in finished]
        if not pending:
            print(arm, "complete", flush=True)
            continue
        tokenizer, model = load_model(adapter)
        with out.open("a", encoding="utf-8") as handle:
            for topic in pending:
                try:
                    row = generate_one(model, tokenizer, topic)
                    error = None
                except RuntimeError as exc:
                    row = {
                        "answer": "", "instruction": topic["instruction"], "prompt_tokens": None,
                        "generated_tokens": 0, "hit_max_new_tokens": False, "latency_seconds": None,
                        "incomplete": True,
                    }
                    error = str(exc)
                record = {
                    "arm": arm,
                    "prompt_id": topic["prompt_id"],
                    "source_id": topic["id"],
                    "group_id": topic["group_id"],
                    "stratum": topic["stratum"],
                    "seed": topic["seed"],
                    "title": topic["title"],
                    "prompt_form": "stored_confirmation_instruction_chat",
                    "error": error,
                    **row,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, topic["prompt_id"], row["generated_tokens"], len(row["answer"].split()), row["latency_seconds"], flush=True)
        del model
        torch.cuda.empty_cache()
    print("generations", sum(1 for line in out.read_text(encoding="utf-8").splitlines() if line.strip()), flush=True)


if __name__ == "__main__":
    main()
