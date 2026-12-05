"""Patel prompted style attributes, distilled with MSE into a linear head.

The paper prompts GPT-3 for stylometric attributes and trains EncT5 with MSE.
EncT5 and GPT-3 are not local. This run prompts the pinned Llama for six of the
paper's targeted features and fits a frozen-hidden linear head with MSE. A
generation probe then adds the predicted attributes, a generic style line, or
no style line. The paper itself does not condition generation on LISA.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PAIRS = ROOT / "experiments/EXP-20261125-003-tinystyler-finetune/raw/pairs.jsonl"
FEATURES = ["sarcasm", "sentence fragment", "an active voice", "a passive voice", "being polite", "positive tone"]
YES = re.compile(r"\byes\b", re.I)


def load():
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model.eval()
    return model


def chat(tokenizer, content: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def generate(model, tokenizer, content: str, new_tokens: int) -> str:
    encoded = tokenizer(chat(tokenizer, content), return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def hidden(model, tokenizer, text: str) -> torch.Tensor:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(model.device)
    with torch.inference_mode():
        last = model(**encoded, output_hidden_states=True).hidden_states[-1]
    return last.mean(dim=1)[0].float().cpu()


def main() -> None:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()][:4]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = load()
    labels = []
    for row in rows:
        scores = []
        for feature in FEATURES:
            prompt = (
                f"Write a description of whether the author of the following passage has any {feature}. "
                f"End with YES or NO.\nPassage: {row['target']}"
            )
            answer = generate(model, tokenizer, prompt, 40)
            scores.append(1.0 if YES.search(answer) else 0.0)
        labels.append(scores)
        print(row["id"], scores, flush=True)
    vectors = torch.stack([hidden(model, tokenizer, row["target"]) for row in rows])
    target = torch.tensor(labels)
    head = nn.Linear(vectors.shape[1], len(FEATURES))
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-2)
    start = head.weight.detach().clone()
    for step in range(30):
        loss = nn.functional.mse_loss(torch.sigmoid(head(vectors)), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    grad_moved = float((head.weight.detach() - start).abs().sum())
    predicted = torch.sigmoid(head(vectors)).detach()
    title = rows[0]["title"]
    notes = ", ".join(feature for feature, value in zip(FEATURES, predicted[0].tolist()) if value >= 0.5) or "no listed attribute"
    arms = {
        "unconditioned": f"Write two sentences in the style of Jason Lemkin about: {title}",
        "generic": f"Write two sentences in a formal style about: {title}",
        "lisa_prompt": f"Write two sentences about: {title}\nStyle attributes: {notes}",
    }
    outputs = {name: generate(model, tokenizer, content, 48) for name, content in arms.items()}
    del model
    report = {
        "features": FEATURES,
        "labels": labels,
        "head_l1_delta": grad_moved,
        "predicted": [[round(value, 3) for value in row] for row in predicted.tolist()],
        "mse": float(nn.functional.mse_loss(predicted, target)),
        "outputs_differ": len(set(outputs.values())) == 3,
        "outputs": outputs,
        "adaptation": "Llama prompts replace GPT-3. A linear head on Llama hidden states replaces EncT5. Generation conditioning is a probe; the paper trains an embedding model.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "lisa.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "outputs"}), flush=True)
    if grad_moved == 0 or not report["outputs_differ"]:
        raise SystemExit("embedding probe did not change the head or the outputs")


if __name__ == "__main__":
    main()
