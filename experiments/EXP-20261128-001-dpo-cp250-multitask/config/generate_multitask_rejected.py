"""Resumable pinned-base rejections for the eligible checkpoint-250 examples."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SFT = ROOT / "experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl"
BLOG_PAIRS = ROOT / "experiments/EXP-20261127-007-dpo-full-blog/raw/pairs.jsonl"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
SEED = 2984000
SNAPSHOT = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
BUDGET = {
    "blog|complete_article": 768,
    "blog|opening": 384,
    "blog|continuation": 1024,
    "x|complete_short": 256,
    "linkedin|complete_short": 512,
}
FLOOR = {
    "blog|complete_article": 40,
    "blog|opening": 30,
    "blog|continuation": 40,
    "x|complete_short": 8,
    "linkedin|complete_short": 30,
}


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def usable(text: str, chosen: str, floor: int) -> str:
    stripped = (text or "").strip()
    words = stripped.split()
    if len(words) < floor:
        return "unusable_short"
    if not any(character.isalpha() for character in stripped):
        return "malformed"
    if " ".join(words) == " ".join((chosen or "").split()):
        return "duplicated_chosen"
    return ""


def examples() -> list[dict]:
    path = EXP / "raw/examples.jsonl"
    if path.exists():
        rows = list(read_jsonl(path))
        if len(rows) == 4000:
            return rows
    blog = {}
    for row in read_jsonl(BLOG_PAIRS):
        blog[(row["prompt"].strip(), row["chosen"].strip())] = row["rejected"]
    rows = []
    source_rows = [json.loads(line) for line in SFT.read_text(encoding="utf-8").splitlines() if line.strip()][:4000]
    for index, row in enumerate(source_rows):
        key = f"{row.get('source')}|{row.get('task')}"
        if key not in BUDGET:
            raise SystemExit(f"unexpected task {key}")
        if row.get("split") != "train" or row.get("admission") != "admitted":
            raise SystemExit(f"ineligible row inside the training slice at {index}")
        prompt = row.get("instruction") or ""
        chosen = row.get("output") or ""
        reused = blog.get((prompt.strip(), chosen.strip())) if key == "blog|complete_article" else None
        rows.append({
            "id": row["document_id"], "group_id": row.get("group_id"), "source": row.get("source"),
            "task": row.get("task"), "task_key": key, "position": index,
            "prompt": prompt, "chosen": chosen, "chosen_words": len(chosen.split()),
            "supervised_tokens": row.get("supervised_tokens"), "max_new_tokens": BUDGET[key],
            "reused_rejected": reused,
        })
    if len(rows) != 4000 or len({row["id"] for row in rows}) != 4000:
        raise SystemExit(f"expected 4000 unique examples, found {len(rows)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    lock = json.loads((ROOT / "research_campaign/DPO_EXTENSIVE_TRAINING_RECIPE_LOCK.json").read_text(encoding="utf-8"))
    if lock.get("learning_rate") != 5e-7:
        raise SystemExit("recipe lock is not 5e-7")
    selected = examples()
    out = EXP / "raw/rejected_generated.jsonl"
    done = {row["id"] for row in read_jsonl(out)}
    pending = []
    reused_ok = 0
    for row in selected:
        if row["id"] in done:
            continue
        if row.get("reused_rejected") and not usable(row["reused_rejected"], row["chosen"], FLOOR[row["task_key"]]):
            reused_ok += 1
            continue
        pending.append(row)
    by_task = {}
    for row in pending:
        by_task[row["task_key"]] = by_task.get(row["task_key"], 0) + 1
    print("pending", len(pending), "reused_ok", reused_ok, "done", len(done), by_task, datetime.now().isoformat(timespec="seconds"), flush=True)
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
            budget = int(row["max_new_tokens"])
            for seed in (seed_used, seed_used + 1000003):
                torch.manual_seed(seed)
                prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
                encoded = tokenizer(prompt, return_tensors="pt")
                with torch.inference_mode():
                    output = model.generate(
                        encoded["input_ids"].to(model.device), attention_mask=encoded["attention_mask"].to(model.device),
                        max_new_tokens=budget, do_sample=True, temperature=0.7, top_p=0.9,
                        repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
                    )
                prompt_tokens = int(encoded["input_ids"].shape[1])
                generated = int(output.shape[1] - prompt_tokens)
                hit_eos = int(output[0, -1]) == tokenizer.eos_token_id and generated < budget
                stop_reason = "end_of_turn" if hit_eos else ("token_cap" if generated >= budget else "other")
                text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
                problem = usable(text, row["chosen"], FLOOR[row["task_key"]])
                attempts.append({"seed": seed, "problem": problem or "ok", "generated_tokens": generated, "stop_reason": stop_reason})
                seed_used = seed
                if not problem:
                    break
            handle.write(json.dumps({
                "id": row["id"], "task_key": row["task_key"], "rejected": text, "origin": "generated",
                "seed": seed_used, "attempts": attempts, "generated_tokens": generated, "stop_reason": stop_reason,
                "snapshot": SNAPSHOT, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15,
                "max_new_tokens": budget,
            }, ensure_ascii=False) + "\n")
            handle.flush()
            if row["position"] % 25 == 0 or attempts[-1]["problem"] != "ok":
                print(row["id"], row["task_key"], stop_reason, generated, attempts[-1]["problem"], flush=True)
    print("generation_complete", flush=True)


if __name__ == "__main__":
    main()
