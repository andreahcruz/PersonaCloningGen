"""Matched screen: pass 2 and step 120 are reused; only step 40 is generated."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from host_finetune.completion_assessment import assess
from host_finetune.voice_distance import style_distance

EXP = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "experiments/EXP-20261201-007-writing-selection/raw/generations.jsonl"
PROFILES = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CONT40 = EXP / "raw/continuation/step_0040"
LIMIT = 4096
EOS = {128009, 128001}
PANEL = [
    {"key": "blog-a", "medium": "blog", "seed": 2986909, "instruction": "Write a blog post in the style of Jason Lemkin about: when a seed-stage founder should hire a recruiter"},
    {"key": "blog-d", "medium": "blog", "seed": 2986921, "instruction": "Write a blog post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "blog-e", "medium": "blog", "seed": 2986922, "instruction": "Write a blog post in the style of Jason Lemkin about: when a VP of sales should still carry a personal quota"},
    {"key": "arch-x", "medium": "x", "seed": 2986931, "instruction": "Write an X post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "arch-li", "medium": "linkedin", "seed": 2986932, "instruction": "Write a LinkedIn post in the style of Jason Lemkin about: founder-led sales"},
]


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def generate(model, tokenizer, instruction: str, seed: int) -> dict:
    messages = [{"role": "user", "content": instruction}]
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    encoded = {"input_ids": ids.to(model.device)}
    prompt_len = int(encoded["input_ids"].shape[1])
    ceiling = LIMIT - prompt_len
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = time.perf_counter()
    eos_ids = EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())
    with torch.inference_mode():
        output = model.generate(
            **encoded, max_new_tokens=ceiling, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, eos_token_id=list(eos_ids),
        )
    new_tokens = output[0, prompt_len:]
    token_ids = [int(token) for token in new_tokens.tolist()]
    hit = len(token_ids) >= ceiling
    reason = "ceiling" if hit else "eos" if token_ids and token_ids[-1] in eos_ids else "other"
    return {
        "answer": tokenizer.decode(new_tokens, skip_special_tokens=True),
        "tokens": len(token_ids), "prompt_tokens": prompt_len, "ceiling": ceiling,
        "seconds": round(time.perf_counter() - started, 3), "hit_ceiling": hit, "stop_reason": reason,
    }


def reused() -> list[dict]:
    wanted = {item["key"] for item in PANEL}
    rows = []
    for line in PRIOR.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("arm") == "A" and row.get("adapter") in {"pass2", "joint-120"} and row.get("key") in wanted:
            rows.append(row)
    return rows


def main() -> None:
    destination = EXP / "raw/screen_generations.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if destination.is_file() and destination.stat().st_size:
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                have.add((row["adapter"], row["key"]))
    else:
        with destination.open("w", encoding="utf-8") as handle:
            for row in reused():
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                have.add((row["adapter"], row["key"]))
    pending = [item for item in PANEL if ("cont40", item["key"]) not in have]
    print(json.dumps({"reused": len(have), "pending_cont40": len(pending)}), flush=True)
    if pending:
        _generate(pending, destination)
    _score(destination)


def _generate(pending: list[dict], destination: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = load_base()
    model = PeftModel.from_pretrained(base, str(CONT40))
    model.eval()
    for item in pending:
        row = generate(model, tokenizer, item["instruction"], item["seed"])
        record = {
            "adapter": "cont40", "key": item["key"], "arm": "A", "medium": item["medium"],
            "panel": "screen", "direct": True, "seed": item["seed"], "instruction": item["instruction"],
            "included": ["instruction"], "omitted": ["guidance", "style_example", "dense", "lightrag"],
            **row,
        }
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({"key": item["key"], "tokens": row["tokens"], "stop": row["stop_reason"], "seconds": row["seconds"]}), flush=True)
    model.unload()
    torch.cuda.empty_cache()


def _score(destination: Path) -> None:
    profiles = json.loads(PROFILES.read_text(encoding="utf-8"))
    style_profiles = {"blog": profiles["train_blog_excluding_panel"]["style"]}
    for key, medium in (("train_x", "x"), ("train_linkedin", "linkedin")):
        if key in profiles and "style" in profiles[key]:
            style_profiles[medium] = profiles[key]["style"]
    summary = {}
    for line in destination.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        scored = assess(row["medium"], row.get("answer") or "", stop_reason=row.get("stop_reason") or "other", hit_ceiling=bool(row.get("hit_ceiling")))
        distance = style_distance(row.get("answer") or "", style_profiles.get(row["medium"]))
        bucket = summary.setdefault(row["adapter"], [])
        bucket.append({
            "key": row["key"], "medium": row["medium"], "finished": scored["finished"],
            "words": scored["words"], "characters": scored["characters"], "stop": row.get("stop_reason"),
            "style": None if distance is None else round(distance, 3), "reason": scored["reason"],
        })
    (EXP / "metrics/screen.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
