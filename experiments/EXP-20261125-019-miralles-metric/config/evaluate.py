"""Extend OSST and compare it with October style distance and Wegmann cosine."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host_finetune.voice_distance import STYLE_FEATURE_NAMES, load_reference_texts, reference_profile, style_distance  # noqa: E402

PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
STYLE = Path.home() / ".cache/huggingface/hub/models--AnnaWegmann--Style-Embedding/snapshots/d7d0f5ca829316a8f5695e49dfce80b86db5e76c"


def load():
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    model = PeftModel.from_pretrained(model, CHECKPOINT)
    model.eval()
    return model


def mean_logprob(model, tokenizer, prompt: str, target: str) -> float:
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
    target_ids = tokenizer(target, add_special_tokens=False, return_tensors="pt").input_ids[0]
    if target_ids.numel() == 0:
        return float("nan")
    ids = torch.cat([prompt_ids, target_ids]).unsqueeze(0).to(model.device)
    with torch.inference_mode():
        logits = model(input_ids=ids).logits[0, :-1, :].float()
    start = int(prompt_ids.shape[0]) - 1
    chosen = logits[start:start + target_ids.shape[0]]
    labels = target_ids.to(model.device)
    return float(torch.log_softmax(chosen, dim=-1).gather(-1, labels.unsqueeze(-1)).mean())


def neutral(model, tokenizer, text: str) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Rewrite the following in a neutral style. Keep the facts.\n{text}"}],
        tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def wegmann(tokenizer, encoder, text: str) -> torch.Tensor:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.inference_mode():
        hidden = encoder(**encoded).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1)
    pooled = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))[0].float()
    return pooled / pooled.norm().clamp_min(1e-8)


def main() -> None:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = load()
    texts = {
        "lemkin_a": rows[10]["target"],
        "lemkin_b": rows[11]["target"],
        "paraphrase": rows[10]["paraphrase"],
        "short": " ".join(rows[10]["target"].split()[:8]),
    }
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "Write two sentences about enterprise software."}], tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(**encoded, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    texts["checkpoint_generation"] = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    with model.disable_adapter():
        with torch.inference_mode():
            bare = model.generate(**encoded, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    texts["base_generation"] = tokenizer.decode(bare[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    texts["twain"] = "You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer, but that ain't no matter."
    neutrals = {name: neutral(model, tokenizer, text) for name, text in texts.items() if name != "short"}
    neutrals["short"] = neutrals["lemkin_a"]
    anchor = texts["lemkin_a"]
    anchor_n = neutrals["lemkin_a"]
    style = reference_profile(load_reference_texts(40)["blog"], STYLE_FEATURE_NAMES)
    style_tok = AutoTokenizer.from_pretrained(STYLE, local_files_only=True)
    encoder = AutoModel.from_pretrained(STYLE, local_files_only=True).eval()
    anchor_vec = wegmann(style_tok, encoder, anchor)
    records = []
    for name, text in texts.items():
        if name == "lemkin_a":
            continue
        one = f"Neutral text: {anchor_n}\nStyled text: {anchor}\nNeutral text: {neutrals[name]}\nStyled text: "
        zero = f"Neutral text: {neutrals[name]}\nStyled text: "
        osst = mean_logprob(model, tokenizer, one, text)
        base = mean_logprob(model, tokenizer, zero, text)
        vector = wegmann(style_tok, encoder, text)
        records.append({
            "name": name,
            "words": len(text.split()),
            "osst": round(osst, 4),
            "nosst_zs": round(osst - base, 4),
            "october_style": round(style_distance(text, style), 3),
            "wegmann_cosine": round(float(torch.dot(anchor_vec, vector)), 3),
            "neutral_words": len(neutrals[name].split()),
        })
        print(records[-1], flush=True)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "comparison.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
