"""Pinned-base rejections for the frozen 128-family draw. Resumable."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
EXTRA = ROOT / "experiments/EXP-20261125-002-dpo-scale-32/raw/rejected_extra.jsonl"
MAX_NEW = 768
SEED = 298128
SNAPSHOT = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    selected = read_jsonl(EXP / "raw" / "selected_families.jsonl")
    if len(selected) != 128:
        raise SystemExit("selection is not 128 families")
    reusable = {row["id"]: row["rejected"] for row in read_jsonl(PAIRS)}
    for row in read_jsonl(EXTRA):
        reusable.setdefault(row["id"], row["rejected"])
    out = EXP / "raw" / "rejected_generated.jsonl"
    done = {row["id"]: row for row in read_jsonl(out)}
    pending = []
    for row in selected:
        if row["id"] in done:
            continue
        stored = reusable.get(row["id"])
        if stored and usable(stored, row["chosen"]):
            pending.append((row, "reused", stored))
            continue
        if stored:
            continue
        pending.append((row, "missing", None))
    print("pending", len(pending), "reused_ok", 128 - len(pending) - len(done), flush=True)
    if not pending:
        print("generation_complete", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model.eval()
    with out.open("a", encoding="utf-8") as handle:
        for row, reason, _stored in pending:
            attempts = []
            text = ""
            generated = 0
            stop_reason = ""
            seed_used = SEED + row["position"]
            for attempt, seed in enumerate((seed_used, seed_used + 1000003)):
                torch.manual_seed(seed)
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True,
                )
                encoded = tokenizer(prompt, return_tensors="pt")
                prompt_tokens = int(encoded["input_ids"].shape[1])
                with torch.inference_mode():
                    output = model.generate(
                        encoded["input_ids"].to(model.device),
                        attention_mask=encoded["attention_mask"].to(model.device),
                        max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
                        repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
                    )
                generated = int(output.shape[1] - prompt_tokens)
                hit_eos = int(output[0, -1]) == tokenizer.eos_token_id and generated < MAX_NEW
                stop_reason = "end_of_turn" if hit_eos else ("token_cap" if generated >= MAX_NEW else "other")
                text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
                problem = usable(text, row["chosen"])
                attempts.append({"seed": seed, "problem": problem or "ok", "generated_tokens": generated, "stop_reason": stop_reason})
                seed_used = seed
                if not problem:
                    break
            record = {
                "id": row["id"], "rejected": text, "origin": "generated", "replaced_reusable": reason == "reused",
                "seed": seed_used, "attempts": attempts, "generated_tokens": generated, "stop_reason": stop_reason,
                "snapshot": SNAPSHOT, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15, "max_new_tokens": MAX_NEW,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(row["id"], stop_reason, generated, attempts[-1]["problem"], flush=True)
    print("generation_complete", flush=True)


if __name__ == "__main__":
    main()
