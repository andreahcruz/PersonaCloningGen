"""Matched four-prompt screen. Writes only this experiment's trajectory file."""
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
from host_finetune.completion_assessment import EVALUATOR_VERSION, assess
from host_finetune.voice_distance import style_distance

EXP = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "experiments/EXP-20261201-001-medium-aware-architecture/metrics/reference_profiles.json"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
LIMIT = 4096
EOS = {128009, 128001}
PANEL = [
    {"key": "blog-d", "medium": "blog", "seed": 2986921, "instruction": "Write a blog post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "blog-e", "medium": "blog", "seed": 2986922, "instruction": "Write a blog post in the style of Jason Lemkin about: when a VP of sales should still carry a personal quota"},
    {"key": "arch-x", "medium": "x", "seed": 2986931, "instruction": "Write an X post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "arch-li", "medium": "linkedin", "seed": 2986932, "instruction": "Write a LinkedIn post in the style of Jason Lemkin about: founder-led sales"},
]


def main() -> None:
    name = sys.argv[1]
    adapter = Path(sys.argv[2])
    destination = EXP / "raw/trajectory_generations.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["adapter"], row["key"]))
    pending = [item for item in PANEL if (name, item["key"]) not in done]
    print(json.dumps({"adapter": name, "pending": len(pending), "evaluator": EVALUATOR_VERSION}), flush=True)
    if not pending:
        return
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    eos_ids = EOS | ({tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set())
    profiles = json.loads(PROFILES.read_text(encoding="utf-8"))
    style_profiles = {"blog": profiles["train_blog_excluding_panel"]["style"]}
    for key, medium in (("train_x", "x"), ("train_linkedin", "linkedin")):
        if key in profiles and "style" in profiles[key]:
            style_profiles[medium] = profiles[key]["style"]
    for item in pending:
        messages = [{"role": "user", "content": item["instruction"]}]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        encoded = {"input_ids": ids.to(model.device)}
        prompt_len = int(encoded["input_ids"].shape[1])
        ceiling = LIMIT - prompt_len
        random.seed(item["seed"])
        torch.manual_seed(item["seed"])
        torch.cuda.manual_seed_all(item["seed"])
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **encoded, max_new_tokens=ceiling, do_sample=True, temperature=0.7, top_p=0.9,
                repetition_penalty=1.15, eos_token_id=list(eos_ids),
            )
        new_tokens = output[0, prompt_len:]
        token_ids = [int(token) for token in new_tokens.tolist()]
        hit = len(token_ids) >= ceiling
        reason = "ceiling" if hit else "eos" if token_ids and token_ids[-1] in eos_ids else "other"
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        scored = assess(item["medium"], answer, stop_reason=reason, hit_ceiling=hit)
        distance = style_distance(answer, style_profiles.get(item["medium"]))
        record = {
            "adapter": name, "key": item["key"], "medium": item["medium"], "seed": item["seed"],
            "instruction": item["instruction"], "answer": answer, "tokens": len(token_ids),
            "prompt_tokens": prompt_len, "stop_reason": reason, "hit_ceiling": hit,
            "seconds": round(time.perf_counter() - started, 3),
            "finished": scored["finished"], "words": scored["words"], "characters": scored["characters"],
            "reason": scored["reason"], "style": None if distance is None else round(distance, 3),
            "evaluator": EVALUATOR_VERSION,
        }
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({key: record[key] for key in ("key", "finished", "words", "characters", "style", "reason", "seconds")}), flush=True)
    model.unload()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
