"""Development generations for the two seeded DPO trajectories.

Existing checkpoint-250 and original-DPO drafts are copied only when the stored
instruction, topic seed, and decoding contract match. Confirmation rows are never read.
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
EDITORS = ROOT / "experiments/EXP-20261123-008-editors-full-screen/raw/generations.jsonl"
ORIGINAL_GENERATIONS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/generations.jsonl"
EXPECTED_CHECKPOINT = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
EXPECTED_DPO = "bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025"
EXPECTED_TOPICS = "f032f58e84205c2e564f9fb058a2312d9c3a8a84105709816dc0c845328c3d46"
SUBSET = [f"development:{index:02d}" for index in range(8)]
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
    if [row["prompt_id"] for row in rows[:8]] != SUBSET:
        raise SystemExit("the frozen eight-title subset is not the first eight development rows")
    if len(rows) != 24:
        raise SystemExit(f"expected 24 development titles, found {len(rows)}")
    return rows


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


def done(path: Path) -> set[tuple[str, str]]:
    found = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                found.add((row["arm"], row["prompt_id"]))
    return found


def reusable(path: Path, arm: str, by_id: dict[str, dict]) -> list[dict]:
    copied = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("arm") != arm:
            continue
        topic = by_id.get(row.get("prompt_id"))
        if topic is None:
            continue
        if int(row.get("seed")) != int(topic["seed"]):
            raise SystemExit(f"seed mismatch for {arm} {row.get('prompt_id')}")
        stored = row.get("instruction")
        rebuilt = f"Write a blog post in the style of Jason Lemkin about: {topic['title']}"
        if topic["instruction"] not in {stored, rebuilt} or rebuilt != topic["instruction"]:
            raise SystemExit(f"instruction mismatch for {arm} {row.get('prompt_id')}")
        if not row.get("answer"):
            raise SystemExit(f"empty reused answer for {arm} {row.get('prompt_id')}")
        copied.append(row)
    return copied


def copy_controls(chosen: list[dict], out: Path, finished: set[tuple[str, str]]) -> None:
    by_id = {row["prompt_id"]: row for row in chosen}
    sources = (
        ("checkpoint_250", EDITORS, "E_checkpoint250"),
        ("original_dpo", ORIGINAL_GENERATIONS, "dpo"),
    )
    with out.open("a", encoding="utf-8") as handle:
        for arm, path, source_arm in sources:
            rows = reusable(path, source_arm, by_id)
            if len(rows) != 24:
                raise SystemExit(f"{source_arm} did not match all 24 development titles")
            for row in rows:
                if (arm, row["prompt_id"]) in finished:
                    continue
                topic = by_id[row["prompt_id"]]
                record = {
                    "arm": arm,
                    "prompt_id": topic["prompt_id"],
                    "source_id": topic["id"],
                    "group_id": topic["group_id"],
                    "stratum": topic["stratum"],
                    "seed": topic["seed"],
                    "title": topic["title"],
                    "prompt_form": "stored_development_instruction_chat",
                    "reused_from": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "reused_arm": source_arm,
                    "answer": row["answer"],
                    "instruction": topic["instruction"],
                    "generated_tokens": row.get("generated_tokens"),
                    "hit_max_new_tokens": row.get("hit_max_new_tokens"),
                    "latency_seconds": row.get("latency_seconds"),
                    "incomplete": False,
                    "error": None,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                finished.add((arm, topic["prompt_id"]))
            print(arm, "reused", len(rows), flush=True)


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
    generated = int(output.shape[1] - prompt_tokens)
    text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
    return {
        "answer": text,
        "instruction": instruction,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated,
        "hit_max_new_tokens": generated >= MAX_NEW,
        "latency_seconds": round(time.perf_counter() - started, 3),
        "incomplete": text == "",
        "error": None,
    }


def write_row(handle, arm: str, topic: dict, row: dict, adapter_hash: str) -> None:
    record = {
        "arm": arm,
        "prompt_id": topic["prompt_id"],
        "source_id": topic["id"],
        "group_id": topic["group_id"],
        "stratum": topic["stratum"],
        "seed": topic["seed"],
        "title": topic["title"],
        "prompt_form": "stored_development_instruction_chat",
        "adapter_sha256": adapter_hash,
        **row,
    }
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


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
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = done(out)
    copy_controls(chosen, out, finished)
    jobs = []
    for seed in (299, 301):
        for step in (6, 12, 18, 24):
            adapter = EXP / "raw" / f"seed_{seed}" / f"step_{step:02d}" / "adapter"
            if not adapter.is_dir():
                raise SystemExit(f"missing adapter {adapter}")
            panel = chosen if step == 24 else [row for row in chosen if row["prompt_id"] in SUBSET]
            jobs.append((f"seed_{seed}_step{step:02d}", adapter, panel, dir_hash(adapter)))
    hashes = {}
    for arm, adapter, panel, digest in jobs:
        hashes.setdefault(digest, []).append(arm)
    (EXP / "metrics" / "generation_adapters.json").write_text(json.dumps({
        "checkpoint_250": EXPECTED_CHECKPOINT,
        "original_dpo": EXPECTED_DPO,
        "jobs": [{"arm": arm, "adapter_sha256": digest, "n": len(panel)} for arm, _, panel, digest in jobs],
        "identical_adapter_groups": [group for group in hashes.values() if len(group) > 1],
    }, indent=2) + "\n", encoding="utf-8")
    produced: dict[str, dict] = {}
    for arm, adapter, panel, digest in jobs:
        pending = [topic for topic in panel if (arm, topic["prompt_id"]) not in finished]
        twin = next((other for other in hashes[digest] if other in produced and other != arm), None)
        if twin is not None:
            with out.open("a", encoding="utf-8") as handle:
                for topic in pending:
                    source = produced[twin][topic["prompt_id"]]
                    row = dict(source)
                    row["copied_from_identical_adapter"] = twin
                    write_row(handle, arm, topic, row, digest)
                    finished.add((arm, topic["prompt_id"]))
            print(arm, "copied_from", twin, flush=True)
            produced[arm] = produced[twin]
            continue
        if not pending:
            print(arm, "complete", flush=True)
            continue
        tokenizer, model = load_model(adapter)
        produced[arm] = {}
        with out.open("a", encoding="utf-8") as handle:
            for topic in pending:
                try:
                    row = generate_one(model, tokenizer, topic)
                except RuntimeError as exc:
                    row = {
                        "answer": "", "instruction": topic["instruction"], "prompt_tokens": None,
                        "generated_tokens": 0, "hit_max_new_tokens": False, "latency_seconds": None,
                        "incomplete": True, "error": str(exc),
                    }
                write_row(handle, arm, topic, row, digest)
                produced[arm][topic["prompt_id"]] = row
                finished.add((arm, topic["prompt_id"]))
                print(arm, topic["prompt_id"], row["generated_tokens"], len((row["answer"] or "").split()), row["latency_seconds"], flush=True)
        del model
        torch.cuda.empty_cache()
    print("generations", sum(1 for line in out.read_text(encoding="utf-8").splitlines() if line.strip()), flush=True)


if __name__ == "__main__":
    main()
