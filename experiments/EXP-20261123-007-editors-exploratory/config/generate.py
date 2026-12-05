"""Four-arm bounded screen. The selection rule file must already exist."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EXP = Path(__file__).resolve().parents[1]
MATH = Path(__file__).resolve().parents[2] / "EXP-20261123-002-editors-style-imitation" / "config"
sys.path.insert(0, str(MATH))
from editors_math import InputDeflation

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
TOPICS = Path(__file__).resolve().parents[2] / "EXP-20261120-002-reverse-instruction-sft" / "FROZEN_EVALUATION_TOPICS.jsonl"


def load_base():
    if not (EXP / "SELECTION_RULE.md").exists():
        raise SystemExit("selection rule is missing")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED,
        local_files_only=True,
        device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
    )
    return tokenizer, model


def suffix(name: str) -> str:
    marker = "layers."
    index = name.find(marker)
    return name[index:] if index >= 0 else name


def install_bases(model, bases: dict) -> int:
    by_suffix = {suffix(name): tensor for name, tensor in bases.items()}
    installed = 0
    for name, module in model.named_modules():
        basis = by_suffix.get(suffix(name))
        if basis is None or not name.endswith(("q_proj", "k_proj", "v_proj")):
            continue
        InputDeflation(basis, strength=1.0).install(module)
        installed += 1
    if installed != 96:
        raise RuntimeError(f"expected 96 deflation hooks, installed {installed}")
    return installed


def generate(model, tokenizer, title: str) -> str:
    prompt = f"Write a blog post in the style of Jason Lemkin about: {title}\n"
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    torch.manual_seed(298)
    with torch.no_grad():
        output = model.generate(
            **encoded,
            max_new_tokens=96,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def topics() -> list[dict]:
    rows = []
    for line in TOPICS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("stage") == "development":
            rows.append(row)
        if len(rows) == 4:
            break
    return rows


def main() -> None:
    chosen = topics()
    bases = torch.load(EXP / "metrics" / "learned_bases.pt", map_location="cpu", weights_only=False)["bases"]
    rows = []
    tokenizer, base = load_base()
    base.eval()
    for topic in chosen:
        rows.append({"arm": "A_base", "prompt_id": topic["prompt_id"], "title": topic["title"], "text": generate(base, tokenizer, topic["title"])})
        print("A", topic["prompt_id"], flush=True)
    hooks = install_bases(base, bases)
    print("B hooks", hooks, flush=True)
    for topic in chosen:
        rows.append({"arm": "B_deflation", "prompt_id": topic["prompt_id"], "title": topic["title"], "text": generate(base, tokenizer, topic["title"])})
        print("B", topic["prompt_id"], flush=True)
    del base
    torch.cuda.empty_cache()
    for arm, folder in (("C_style", "style_plain_adapter"), ("D_editors", "style_deflated_adapter")):
        tokenizer, model = load_base()
        model = PeftModel.from_pretrained(model, EXP / "raw" / folder)
        model.eval()
        if arm == "D_editors":
            print("D hooks", install_bases(model, bases), flush=True)
        for topic in chosen:
            rows.append({"arm": arm, "prompt_id": topic["prompt_id"], "title": topic["title"], "text": generate(model, tokenizer, topic["title"])})
            print(arm, topic["prompt_id"], flush=True)
        del model
        torch.cuda.empty_cache()
    out = EXP / "raw" / "generations.jsonl"
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
