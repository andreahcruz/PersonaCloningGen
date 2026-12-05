"""Miralles one-shot style-transfer log probabilities.

OSST(t2|t1) = log P[t2 | N(t2); t1, N(t1)].
nOSST-ZS subtracts log P[t2 | N(t2)].
The neutralizer is the local instruction model. Scores are mean token log
probabilities so texts of different lengths can be compared. This is an
attribution score, not a decoding intervention.
"""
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
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
TWAIN = Path(r"D:\hf-models\authormix\texts\twain_76.txt")


def load(adapter: bool):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    if adapter:
        model = PeftModel.from_pretrained(model, CHECKPOINT, is_trainable=False)
    model.eval()
    return model


def mean_logprob(model, tokenizer, prompt: str, target: str) -> float:
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
    target_ids = tokenizer(target, add_special_tokens=False, return_tensors="pt").input_ids[0]
    ids = torch.cat([prompt_ids, target_ids]).unsqueeze(0).to(model.device)
    with torch.inference_mode():
        logits = model(input_ids=ids).logits[0, :-1, :]
    start = prompt_ids.shape[0] - 1
    chosen = logits[start:start + target_ids.shape[0]].float()
    labels = target_ids.to(model.device)
    token_lp = torch.log_softmax(chosen, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return float(token_lp.mean())


def neutralize(model, tokenizer, text: str) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Rewrite the following in a neutral style.\n{text}"}],
        tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def score_pair(model, tokenizer, left: str, right: str, left_n: str, right_n: str) -> dict:
    one_shot = f"Neutral text: {left_n}\nStyled text: {left}\nNeutral text: {right_n}\nStyled text: "
    zero_shot = f"Neutral text: {right_n}\nStyled text: "
    osst = mean_logprob(model, tokenizer, one_shot, right)
    base = mean_logprob(model, tokenizer, zero_shot, right)
    return {"osst": round(osst, 4), "zero_shot": round(base, 4), "nosst_zs": round(osst - base, 4)}


def main() -> None:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    twain_sentence = "You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer, but that ain't no matter."
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = load(True)
    texts = {
        "lemkin_a": rows[0]["target"],
        "lemkin_b": rows[4]["target"],
        "twain": twain_sentence,
    }
    neutral = {name: neutralize(model, tokenizer, text) for name, text in texts.items()}
    pairs = {
        "same_author": score_pair(model, tokenizer, texts["lemkin_a"], texts["lemkin_b"], neutral["lemkin_a"], neutral["lemkin_b"]),
        "cross_author": score_pair(model, tokenizer, texts["lemkin_a"], texts["twain"], neutral["lemkin_a"], neutral["twain"]),
        "lemkin_to_paraphrase_content": score_pair(model, tokenizer, texts["lemkin_a"], rows[0]["paraphrase"], neutral["lemkin_a"], rows[0]["paraphrase"]),
    }
    del model
    torch.cuda.empty_cache()
    base = load(False)
    base_pair = score_pair(base, tokenizer, texts["lemkin_a"], texts["lemkin_b"], neutral["lemkin_a"], neutral["lemkin_b"])
    report = {
        "checkpoint250": pairs,
        "base_same_author": base_pair,
        "neutral": neutral,
        "formula": "mean token log P of the styled target; nOSST-ZS subtracts the no-example log P",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "osst.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(pairs), flush=True)
    if abs(pairs["same_author"]["osst"] - pairs["same_author"]["zero_shot"]) < 1e-6:
        raise SystemExit("the one-shot context did not change the log probability")


if __name__ == "__main__":
    main()
