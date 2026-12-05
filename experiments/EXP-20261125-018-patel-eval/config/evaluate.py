"""Score six Patel attributes on texts the head was not fit to.

The original paper trains EncT5 by MSE on GPT-3 attribute labels. This run
uses the local prompted labels only. Generation conditioning stays the probe
already recorded in EXP-20261125-013.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
CHECKPOINT = ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250"
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
FEATURES = ["sarcasm", "sentence fragment", "an active voice", "a passive voice", "being polite", "positive tone"]
YES = re.compile(r"\byes\b", re.I)


def draft(model, tokenizer, content: str) -> str:
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def load(adapter: bool):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    if adapter:
        model = PeftModel.from_pretrained(model, CHECKPOINT)
    model.eval()
    return model


def answer(model, tokenizer, text: str, feature: str) -> float:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Does the author of this passage show {feature}? Reply YES or NO.\nPassage: {text}"}],
        tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    text_out = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
    return 1.0 if YES.search(text_out) else 0.0


def hidden(model, tokenizer, text: str) -> torch.Tensor:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(model.device)
    with torch.inference_mode():
        last = model(**encoded, output_hidden_states=True).hidden_states[-1]
    return last.mean(dim=1)[0].float().cpu()


def main() -> None:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    prior = json.loads((ROOT / "experiments/EXP-20261125-013-patel/metrics/lisa.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    base = load(False)
    train_vectors = torch.stack([hidden(base, tokenizer, row["target"]) for row in rows[:4]])
    labels = torch.tensor(prior["labels"], dtype=torch.float32)
    head = torch.nn.Linear(train_vectors.shape[1], len(FEATURES))
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-2)
    for _ in range(30):
        loss = torch.nn.functional.mse_loss(torch.sigmoid(head(train_vectors)), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    held = rows[8:10]
    base_text = draft(base, tokenizer, "Write two sentences about hiring a vice president.")
    groups = {
        "heldout_authentic": [row["target"] for row in held],
        "heldout_paraphrase": [row["paraphrase"] for row in held],
        "heldout_short": [" ".join(row["target"].split()[:40]) for row in held],
        "other_author": ["You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer, but that ain't no matter."],
        "base_generation": [base_text],
    }
    vectors = {name: torch.stack([hidden(base, tokenizer, text) for text in texts]) for name, texts in groups.items()}
    del base
    torch.cuda.empty_cache()
    tuned = load(True)
    tuned_text = draft(tuned, tokenizer, "Write two sentences about hiring a vice president.")
    groups["checkpoint250_generation"] = [tuned_text]
    vectors["checkpoint250_generation"] = hidden(tuned, tokenizer, tuned_text).unsqueeze(0)
    table = {}
    with torch.inference_mode():
        for name, texts in groups.items():
            predicted = torch.sigmoid(head(vectors[name])).tolist()
            table[name] = {
                "predicted": [[round(value, 3) for value in row] for row in predicted],
                "mean": [round(sum(row[index] for row in predicted) / len(predicted), 3) for index in range(len(FEATURES))],
                "words": [len(text.split()) for text in texts],
            }
            print(name, table[name]["mean"], flush=True)
    report = {
        "features": FEATURES,
        "fit": "Repeat linear head on the four original prompted labels. The first head was not saved. Not EncT5.",
        "train_mse": round(float(torch.nn.functional.mse_loss(torch.sigmoid(head(train_vectors)), labels)), 4),
        "groups": table,
        "generation_probe_outputs_differ": prior["outputs_differ"],
        "representation_note": "Attribute scores are the repeat head. They are not a generation result.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "attributes.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
