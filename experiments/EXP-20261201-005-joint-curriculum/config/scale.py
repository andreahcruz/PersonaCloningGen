"""Reversible pass-2 scale diagnostic. Does not save or train."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
PANEL = [
    {"key": "fact-8", "seed": 2986701, "ceiling": 192, "instruction": "Write a short blog post in the style of Jason Lemkin. Use the supplied figures and no others. Ashwick Forge has $8.2 million ARR and 17 customers."},
    {"key": "fact-19", "seed": 2986702, "ceiling": 192, "instruction": "Write a short blog post in the style of Jason Lemkin. Use the supplied figures and no others. Ashwick Forge has $19.6 million ARR and 17 customers."},
    {"key": "x-topic", "seed": 2986703, "ceiling": 128, "instruction": "Write an X post in the style of Jason Lemkin about: founder-led sales"},
    {"key": "blog", "seed": 2986704, "ceiling": 256, "instruction": "Write a blog post in the style of Jason Lemkin about: hiring the first VP of Customer Success"},
]


def dir_hash(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def set_scale(model, factor: float) -> int:
    changed = 0
    for module in model.modules():
        if hasattr(module, "set_scale"):
            module.set_scale("default", factor)
            changed += 1
    if changed == 0:
        raise SystemExit("no LoRA scale handles")
    return changed


def main() -> None:
    if dir_hash(PASS2) != EXPECTED:
        raise SystemExit("pass 2 hash mismatch")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(model, str(PASS2))
    model.eval()
    destination = EXP / "raw/scale.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    for factor in (0, 0.25, 0.5, 0.75, 1):
        set_scale(model, factor)
        for item in PANEL:
            messages = [{"role": "user", "content": item["instruction"]}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(text, return_tensors="pt").to(model.device)
            random.seed(item["seed"])
            torch.manual_seed(item["seed"])
            torch.cuda.manual_seed_all(item["seed"])
            with torch.inference_mode():
                output = model.generate(
                    **encoded, max_new_tokens=item["ceiling"], do_sample=True, temperature=0.7,
                    top_p=0.9, repetition_penalty=1.15,
                )
            new_tokens = output[0, encoded["input_ids"].shape[1]:]
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
            row = {"scale": factor, "key": item["key"], "answer": answer, "tokens": int(new_tokens.shape[0])}
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps({"scale": factor, "key": item["key"], "tokens": row["tokens"]}), flush=True)
    if dir_hash(PASS2) != EXPECTED:
        raise SystemExit("pass 2 changed during the diagnostic")


if __name__ == "__main__":
    main()
