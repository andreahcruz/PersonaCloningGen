"""Development drafts for unmodified Llama and direct DPO. Confirmation rows are skipped."""
from __future__ import annotations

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
PRIOR = ROOT / "experiments/EXP-20261126-007-dpo-full-document/raw/generations.jsonl"
MAX_NEW = 2008
WINDOW = 8192
COPIES = (
    ("checkpoint_250", "checkpoint_250"),
    ("original_dpo", "original_dpo"),
    ("optimized_896_step12", "optimized_896_step12"),
    ("optimized_896_step24", "optimized_896_step24"),
)


def dir_hash(path: Path) -> str:
    import hashlib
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


def copy_arm(source: Path, source_arm: str, arm: str, by_id: dict, out, finished: set) -> None:
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("arm") != source_arm or row.get("prompt_id") not in by_id:
            continue
        topic = by_id[row["prompt_id"]]
        if int(row.get("seed")) != int(topic["seed"]):
            continue
        if (arm, topic["prompt_id"]) in finished:
            continue
        hit_max = bool(row.get("hit_max_new_tokens")) or (
            isinstance(row.get("generated_tokens"), int) and row["generated_tokens"] >= MAX_NEW
        )
        record = {
            "arm": arm, "prompt_id": topic["prompt_id"], "source_id": topic["id"],
            "group_id": topic["group_id"], "stratum": topic["stratum"], "seed": topic["seed"],
            "title": topic["title"], "instruction": topic["instruction"], "answer": row["answer"],
            "generated_tokens": row.get("generated_tokens"), "hit_max_new_tokens": hit_max,
            "stop_reason": row.get("stop_reason") or ("token_cap" if hit_max else "end_of_turn"),
            "reused_from": str(source.relative_to(ROOT)).replace("\\", "/"), "reused_arm": source_arm,
        }
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        finished.add((arm, topic["prompt_id"]))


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


def generate_one(model, tokenizer, topic: dict) -> dict:
    torch.manual_seed(int(topic["seed"]))
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": topic["instruction"]}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW > WINDOW:
        raise RuntimeError("prompt exceeds the window")
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device), attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
        )
    generated = int(output.shape[1] - prompt_tokens)
    hit_eos = int(output[0, -1]) == tokenizer.eos_token_id and generated < MAX_NEW
    stop_reason = "end_of_turn" if hit_eos else ("token_cap" if generated >= MAX_NEW else "other")
    text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
    return {
        "answer": text, "instruction": topic["instruction"], "prompt_tokens": prompt_tokens,
        "generated_tokens": generated, "hit_max_new_tokens": generated >= MAX_NEW,
        "hit_eos": hit_eos, "stop_reason": stop_reason,
    }


def main() -> None:
    chosen = topics()
    by_id = {row["prompt_id"]: row for row in chosen}
    out_path = EXP / "raw" / "generations.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done(out_path)
    with out_path.open("a", encoding="utf-8") as handle:
        for source_arm, arm in COPIES:
            copy_arm(PRIOR, source_arm, arm, by_id, handle, finished)
            print(arm, "reused", len([key for key in finished if key[0] == arm]), flush=True)
    jobs = [
        ("unmodified_llama", None, "none"),
        ("direct_dpo_step12", EXP / "raw/direct_llama/step_12/adapter", None),
        ("direct_dpo_step24", EXP / "raw/direct_llama/step_24/adapter", None),
    ]
    resolved = []
    for arm, adapter, digest in jobs:
        resolved.append((arm, adapter, digest if digest is not None else (dir_hash(adapter) if adapter else "none")))
    for arm, adapter, digest in resolved:
        pending = [topic for topic in chosen if (arm, topic["prompt_id"]) not in finished]
        if not pending:
            print(arm, "complete", flush=True)
            continue
        tokenizer, model = load_model(adapter)
        with out_path.open("a", encoding="utf-8") as handle:
            for topic in pending:
                row = generate_one(model, tokenizer, topic)
                record = {
                    "arm": arm, "prompt_id": topic["prompt_id"], "source_id": topic["id"],
                    "group_id": topic["group_id"], "stratum": topic["stratum"], "seed": topic["seed"],
                    "title": topic["title"], "adapter_sha256": digest, **row,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                finished.add((arm, topic["prompt_id"]))
                print(arm, topic["prompt_id"], row["stop_reason"], row["generated_tokens"], flush=True)
        del model
        torch.cuda.empty_cache()
    print("generation_complete", flush=True)


if __name__ == "__main__":
    main()
