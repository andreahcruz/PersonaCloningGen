"""Development generations for the two new DPO arms. Confirmation rows are not read."""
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
EDITORS = ROOT / "experiments/EXP-20261123-008-editors-full-screen/raw/generations.jsonl"
ORIGINAL = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/generations.jsonl"
REPLAY = ROOT / "experiments/EXP-20261126-002-dpo-reproducibility/raw/generations.jsonl"
REPLAY_STEP12 = ROOT / "experiments/EXP-20261126-002-dpo-reproducibility/raw/seed_299/step_12/adapter"
MAX_NEW = 2008
WINDOW = 8192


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
    copied = 0
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("arm") != source_arm:
            continue
        topic = by_id.get(row.get("prompt_id"))
        if topic is None or int(row.get("seed")) != int(topic["seed"]):
            continue
        if (arm, topic["prompt_id"]) in finished:
            continue
        hit_max = bool(row.get("hit_max_new_tokens"))
        stop_reason = row.get("stop_reason")
        if stop_reason is None:
            stop_reason = "token_cap" if hit_max else "end_of_turn"
        record = {
            "arm": arm, "prompt_id": topic["prompt_id"], "source_id": topic["id"],
            "group_id": topic["group_id"], "stratum": topic["stratum"], "seed": topic["seed"],
            "title": topic["title"], "instruction": topic["instruction"], "answer": row["answer"],
            "generated_tokens": row.get("generated_tokens"), "hit_max_new_tokens": row.get("hit_max_new_tokens"),
            "hit_eos": row.get("hit_eos"), "stop_reason": stop_reason,
            "stop_reason_inferred": row.get("stop_reason") is None,
            "reused_from": str(source.relative_to(ROOT)).replace("\\", "/"), "reused_arm": source_arm,
        }
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        finished.add((arm, topic["prompt_id"]))
        copied += 1
    kept = len([key for key in finished if key[0] == arm])
    if arm == "replay_step12":
        if kept < 8:
            raise SystemExit(f"{arm} has {kept} archived rows")
    elif kept != 24:
        raise SystemExit(f"{arm} copied {copied} rows and now has {kept}")
    print(arm, "reused", len([key for key in finished if key[0] == arm]), flush=True)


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
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": topic["instruction"]}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    started = time.perf_counter()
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
        "latency_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> None:
    if prompt_tokens_guard():
        pass
    chosen = topics()
    by_id = {row["prompt_id"]: row for row in chosen}
    out_path = EXP / "raw" / "generations.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done(out_path)
    with out_path.open("a", encoding="utf-8") as handle:
        copy_arm(EDITORS, "E_checkpoint250", "checkpoint_250", by_id, handle, finished)
        copy_arm(ORIGINAL, "dpo", "original_dpo", by_id, handle, finished)
        copy_arm(REPLAY, "seed_299_step12", "replay_step12", by_id, handle, finished)
        copy_arm(REPLAY, "seed_299_step24", "replay_step24", by_id, handle, finished)
    jobs = [("replay_step12", REPLAY_STEP12, dir_hash(REPLAY_STEP12))]
    for arm, directory in (
        ("optimized_896_step12", EXP / "raw/short_896/step_12/adapter"),
        ("optimized_896_step24", EXP / "raw/short_896/step_24/adapter"),
        ("full_document_step12", EXP / "raw/full_5137/step_12/adapter"),
        ("full_document_step24", EXP / "raw/full_5137/step_24/adapter"),
    ):
        jobs.append((arm, directory, dir_hash(directory)))
    for arm, adapter, digest in jobs:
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
                    "title": topic["title"], "adapter_sha256": digest,
                    "filled_missing_historical_rows": arm == "replay_step12", **row,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                finished.add((arm, topic["prompt_id"]))
                print(arm, topic["prompt_id"], row["stop_reason"], row["generated_tokens"], flush=True)
        del model
        torch.cuda.empty_cache()
    print("generation_complete", flush=True)


def prompt_tokens_guard() -> bool:
    if WINDOW < MAX_NEW:
        raise SystemExit("window is smaller than the generation cap")
    return False


if __name__ == "__main__":
    main()
