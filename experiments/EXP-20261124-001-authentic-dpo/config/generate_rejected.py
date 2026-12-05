"""Generate rejected articles for two frozen policies. Checkpoint 250 is not written."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
MAX_NEW = 768
WINDOW = 8192


def load_base():
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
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
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
    return {"rejected": text, "rejected_words": len(text.split()), "generated_tokens": int(output.shape[1] - prompt_tokens), "instruction": instruction, "prompt_tokens": prompt_tokens}


def done(path: Path) -> set[tuple[str, str]]:
    found = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                found.add((row["source"], row["id"]))
    return found


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    selected = [json.loads(line) for line in (EXP / "raw" / "selected.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out = EXP / "raw" / "rejected.jsonl"
    finished = done(out)
    arms = (("base", None), ("checkpoint250", CHECKPOINT))
    for name, adapter in arms:
        pending = [row for row in selected if (name, row["id"]) not in finished]
        if not pending:
            print(name, "complete", flush=True)
            continue
        tokenizer, model = load_base()
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
            model.eval()
        with out.open("a", encoding="utf-8") as handle:
            for index, row in enumerate(pending):
                generated = generate(model, tokenizer, row["title"], 298 + index)
                record = {"source": name, "id": row["id"], "title": row["title"], **generated}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(name, row["id"], generated["generated_tokens"], generated["rejected_words"], flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
