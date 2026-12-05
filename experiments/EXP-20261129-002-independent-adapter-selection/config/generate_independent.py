"""Independent drafts for the four frozen finalists. Resumable. Confirmation and gold stay unread."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PANEL = json.loads((EXP / "metrics/eligibility_audit.json").read_text(encoding="utf-8"))["panel"]
FINALISTS = (
    ("checkpoint_250", ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"),
    ("original_dpo", ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter"),
    ("blog_pass1", ROOT / "experiments/EXP-20261127-007-dpo-full-blog/raw/full_blog/step_1577/adapter"),
    ("multitask_pass2", ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"),
)
MAX_NEW = 2008


def main() -> None:
    if len(PANEL) not in {48, 64}:
        raise SystemExit(f"panel size {len(PANEL)} is not a frozen size")
    out_path = EXP / "raw/generations.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                finished.add((row["arm"], row["panel_index"], row["seed"]))
    pending = [
        (arm, path, item, seed)
        for arm, path in FINALISTS
        for item in PANEL
        for seed in (item["seed_a"], item["seed_b"])
        if (arm, item["panel_index"], seed) not in finished
    ]
    if not pending:
        print("generation_complete", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = None
    loaded = None
    with out_path.open("a", encoding="utf-8") as handle:
        for arm, path, item, seed in pending:
            if loaded != path:
                del model
                torch.cuda.empty_cache()
                base = AutoModelForCausalLM.from_pretrained(PINNED, local_files_only=True, device_map="cuda", quantization_config=quant)
                model = PeftModel.from_pretrained(base, path, is_trainable=False)
                loaded = path
                model.eval()
                print("loaded", arm, flush=True)
            instruction = f"Write a blog post in the style of Jason Lemkin about: {item['title']}"
            torch.manual_seed(int(seed))
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, return_tensors="pt")
            prompt_tokens = int(encoded["input_ids"].shape[1])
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
            handle.write(json.dumps({
                "arm": arm, "panel_index": item["panel_index"], "url": item["url"], "title": item["title"],
                "seed": seed, "instruction": instruction, "answer": text,
                "prompt_tokens": prompt_tokens, "generated_tokens": generated,
                "hit_max_new_tokens": generated >= MAX_NEW, "stop_reason": stop_reason,
            }, ensure_ascii=False) + "\n")
            handle.flush()
            print(arm, item["panel_index"], seed, generated, stop_reason, flush=True)
    print("generation_complete", flush=True)


if __name__ == "__main__":
    main()
