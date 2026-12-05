"""Development-title generations for the DPO and continued-SFT adapters."""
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
WINDOW = 8192


def load(adapter: Path):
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


def generate(model, tokenizer, title: str, seed: int) -> dict:
    torch.manual_seed(seed)
    instruction = f"Write a blog post in the style of Jason Lemkin about: {title}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + MAX_NEW > WINDOW:
        raise RuntimeError("prompt exceeds the window")
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
    return {"answer": text, "generated_tokens": int(output.shape[1] - prompt_tokens), "instruction": instruction}


def topics() -> list[dict]:
    rows = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("stage") == "development" and row.get("condition") == "p0":
                rows.append(row)
    if len(rows) != 24:
        raise RuntimeError(f"expected 24 development titles, found {len(rows)}")
    return rows


def done(path: Path) -> set[tuple[str, str]]:
    found = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                found.add((row["arm"], row["prompt_id"]))
    return found


def main() -> None:
    chosen = topics()
    out = EXP / "raw" / "generations.jsonl"
    finished = done(out)
    arms = (("dpo", EXP / "raw" / "dpo_adapter"), ("sft", EXP / "raw" / "sft_adapter"))
    for arm, adapter in arms:
        pending = [topic for topic in chosen if (arm, topic["prompt_id"]) not in finished]
        if not pending:
            print(arm, "complete", flush=True)
            continue
        tokenizer, model = load(adapter)
        with out.open("a", encoding="utf-8") as handle:
            for topic in pending:
                row = generate(model, tokenizer, topic["title"], int(topic["seed"]))
                record = {
                    "arm": arm, "prompt_id": topic["prompt_id"], "source_id": topic["id"],
                    "title": topic["title"], "seed": topic["seed"], "prompt_form": "title_instruction_chat", **row,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(arm, topic["prompt_id"], row["generated_tokens"], len(row["answer"].split()), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
