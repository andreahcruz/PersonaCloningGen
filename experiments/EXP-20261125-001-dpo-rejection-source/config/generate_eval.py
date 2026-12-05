"""Development drafts for the checkpoint-250-rejection adapter. Exploratory only."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TOPICS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl"
MAX_NEW = 2008


def main() -> None:
    if not (EXP / "EVAL_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model = PeftModel.from_pretrained(model, EXP / "raw" / "dpo_adapter", is_trainable=False)
    model.eval()
    topics = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("stage") == "development" and row.get("condition") == "p0":
                topics.append(row)
    if len(topics) != 24:
        raise RuntimeError(f"expected 24 development titles, found {len(topics)}")
    out = EXP / "raw" / "generations.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["prompt_id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        for topic in topics:
            if topic["prompt_id"] in done:
                continue
            torch.manual_seed(int(topic["seed"]))
            instruction = f"Write a blog post in the style of Jason Lemkin about: {topic['title']}"
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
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
            text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
            record = {
                "arm": "dpo_checkpoint_rejected", "prompt_id": topic["prompt_id"], "source_id": topic["id"],
                "title": topic["title"], "stratum": topic["stratum"], "seed": topic["seed"],
                "answer": text, "generated_tokens": int(output.shape[1] - prompt_tokens),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(topic["prompt_id"], record["generated_tokens"], len(text.split()), flush=True)


if __name__ == "__main__":
    main()
