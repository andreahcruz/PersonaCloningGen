"""Resumable pinned-base rejections for every eligible train blog family."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "experiments/EXP-20261111-007-multitask-preparation-repair/raw/document_ledger.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
REUSE = [
    ROOT / "experiments/EXP-20261127-005-dpo-scale-128/raw/pairs.jsonl",
    ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl",
    ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/rejected_extra.jsonl",
]
MAX_NEW = 768
SEED = 2981577
SNAPSHOT = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
INSTRUCTION = "Write a blog post in the style of Jason Lemkin about: {title}"


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def usable(text: str, chosen: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    words = stripped.split()
    if len(words) < 40:
        return "unusable_short"
    if not any(character.isalpha() for character in stripped):
        return "malformed"
    if " ".join(words) == " ".join(chosen.split()):
        return "duplicated_chosen"
    return ""


def families() -> list[dict]:
    path = EXP / "raw/families.jsonl"
    if path.exists():
        rows = list(read_jsonl(path))
        if len(rows) == 1577:
            return rows
    held = set()
    for row in read_jsonl(TOPICS):
        if row.get("stage") in {"development", "confirmation"}:
            held.add(row.get("group_id"))
            held.add(row.get("id"))
    cleaned = {index: row for index, row in enumerate(read_jsonl(CLEAN), start=1)}
    grouped = {}
    for row in read_jsonl(LEDGER):
        if row.get("source") == "blog" and row.get("disposition") == "admitted" and row.get("split") == "train" and (row.get("title") or "").strip():
            if row.get("group_id") in held or row.get("id") in held:
                continue
            grouped.setdefault(row["group_id"], row)
    rows = []
    for group, row in grouped.items():
        article = cleaned[row["source_line"]]
        rows.append({
            "id": row["id"], "group_id": group, "title": row["title"], "source_line": row["source_line"],
            "chosen": article["content"], "date": article["date"],
            "words": len(article["content"].split()),
            "prompt": INSTRUCTION.format(title=row["title"]),
            "dear": row["title"].lower().startswith("dear saastr"),
        })
    rows.sort(key=lambda item: int(item["id"].split(":")[1]))
    if len(rows) != 1577:
        raise SystemExit(f"expected 1577 families, found {len(rows)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            row["position"] = index
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    if not (ROOT / "research_campaign/DPO_EXTENSIVE_TRAINING_RECIPE_LOCK.json").exists():
        raise SystemExit("recipe lock missing")
    selected = families()
    reusable = {}
    for path in REUSE:
        for row in read_jsonl(path):
            if row.get("id") and row.get("rejected"):
                reusable.setdefault(row["id"], row["rejected"])
    out = EXP / "raw/rejected_generated.jsonl"
    done = {row["id"] for row in read_jsonl(out)}
    pending = []
    reused_ok = 0
    for row in selected:
        if row["id"] in done:
            continue
        stored = reusable.get(row["id"])
        if stored and not usable(stored, row["chosen"]):
            reused_ok += 1
            continue
        pending.append(row)
    print("pending", len(pending), "reused_ok", reused_ok, "done", len(done), datetime.now().isoformat(timespec="seconds"), flush=True)
    if not pending:
        print("generation_complete", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    model.eval()
    with out.open("a", encoding="utf-8") as handle:
        for row in pending:
            text = ""
            generated = 0
            stop_reason = ""
            seed_used = SEED + row["position"]
            attempts = []
            for seed in (seed_used, seed_used + 1000003):
                torch.manual_seed(seed)
                prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
                encoded = tokenizer(prompt, return_tensors="pt")
                with torch.inference_mode():
                    output = model.generate(
                        encoded["input_ids"].to(model.device), attention_mask=encoded["attention_mask"].to(model.device),
                        max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
                        repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
                    )
                prompt_tokens = int(encoded["input_ids"].shape[1])
                generated = int(output.shape[1] - prompt_tokens)
                hit_eos = int(output[0, -1]) == tokenizer.eos_token_id and generated < MAX_NEW
                stop_reason = "end_of_turn" if hit_eos else ("token_cap" if generated >= MAX_NEW else "other")
                text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
                problem = usable(text, row["chosen"])
                attempts.append({"seed": seed, "problem": problem or "ok", "generated_tokens": generated, "stop_reason": stop_reason})
                seed_used = seed
                if not problem:
                    break
            handle.write(json.dumps({
                "id": row["id"], "rejected": text, "origin": "generated", "seed": seed_used,
                "attempts": attempts, "generated_tokens": generated, "stop_reason": stop_reason,
                "snapshot": SNAPSHOT, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15, "max_new_tokens": MAX_NEW,
            }, ensure_ascii=False) + "\n")
            handle.flush()
            if row["position"] % 25 == 0 or attempts[-1]["problem"] != "ok":
                print(row["id"], stop_reason, generated, attempts[-1]["problem"], flush=True)
    print("generation_complete", flush=True)


if __name__ == "__main__":
    main()
