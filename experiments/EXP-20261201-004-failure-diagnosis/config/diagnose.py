"""Matched checkpoint ladder and inference checks. Does not train."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EXP3 = ROOT / "experiments/EXP-20261201-003-mixed-sft"
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
MODELS = {
    "base": None,
    "cp250": ROOT / "experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250",
    "dpo-pass1": ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_4000/adapter",
    "pass2": PASS2,
    "preservation": EXP3 / "raw/preservation/step_0040",
    "authentic": EXP3 / "raw/authentic/step_0200",
    "synthetic": EXP3 / "raw/synthetic/step_0040",
}
FULL = {"base", "cp250", "dpo-pass1", "pass2"}
SHORT = {"repeat", "associate", "blog-fact", "blog-counter", "blog-plain"}


def dir_hash(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def load(tokenizer, name: str):
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    adapter = MODELS[name]
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model


def encode(tokenizer, messages: list[dict], direct: bool) -> dict:
    if direct:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        return {"input_ids": ids}
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt")


def generate(model, tokenizer, messages, seed, ceiling, penalty, sample, direct) -> dict:
    encoded = encode(tokenizer, messages, direct)
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    kwargs = {"max_new_tokens": ceiling, "do_sample": sample, "repetition_penalty": penalty}
    if sample:
        kwargs.update({"temperature": 0.7, "top_p": 0.9})
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**encoded, **kwargs)
    new_tokens = output[0, encoded["input_ids"].shape[1]:]
    return {
        "answer": tokenizer.decode(new_tokens, skip_special_tokens=True),
        "tokens": int(new_tokens.shape[0]),
        "prompt_tokens": int(encoded["input_ids"].shape[1]),
        "prompt_prefix": encoded["input_ids"][0, :4].tolist(),
        "seconds": round(time.perf_counter() - started, 3),
    }


def logprob(model, tokenizer, messages, continuation: str, direct: bool) -> float:
    encoded = encode(tokenizer, messages, direct)
    ids = encoded["input_ids"]
    cont = tokenizer(continuation, add_special_tokens=False, return_tensors="pt")["input_ids"]
    full = torch.cat([ids, cont], dim=1).to(model.device)
    with torch.inference_mode():
        logits = model(full).logits[0, ids.shape[1] - 1: -1].float()
    picked = F.log_softmax(logits, dim=-1).gather(1, cont[0].to(model.device).unsqueeze(1)).sum()
    return round(float(picked), 4)


def append(path: Path, row: dict, done: set[tuple]) -> None:
    key = (row["adapter"], row["key"], row.get("setting", "ladder"))
    if key in done:
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    done.add(key)
    print(json.dumps({k: row[k] for k in ("adapter", "key", "setting", "tokens") if k in row}), flush=True)


def main() -> None:
    if dir_hash(PASS2) != EXPECTED:
        raise SystemExit("pass 2 hash mismatch")
    command = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    panel = json.loads((EXP / "config/panel.json").read_text(encoding="utf-8"))
    destination = EXP / "raw/runs.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.exists():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["adapter"], row["key"], row.get("setting", "ladder")))
    names = ["base", "cp250", "dpo-pass1", "pass2"] if command == "ladder" else ["base", "pass2"]
    if command == "candidates":
        names = ["preservation", "authentic", "synthetic"]
    for name in names:
        model = load(tokenizer, name)
        if command in {"ladder", "candidates"}:
            for item in panel:
                if name not in FULL and item["key"] not in SHORT:
                    continue
                if (name, item["key"], "ladder") in done:
                    continue
                result = generate(
                    model, tokenizer, [{"role": "user", "content": item["instruction"]}],
                    item["seed"], item["ceiling"], 1.15, True, False,
                )
                append(destination, {"adapter": name, "key": item["key"], "setting": "ladder", "kind": item["kind"], **result}, done)
        if command == "inference" and name in {"base", "pass2"}:
            fact = next(item for item in panel if item["key"] == "blog-fact")
            repeat = next(item for item in panel if item["key"] == "repeat")
            messages = [{"role": "user", "content": fact["instruction"]}]
            for penalty, sample, direct, setting in (
                (1.15, False, False, "greedy-historical-1.15"),
                (1.0, False, False, "greedy-historical-1.0"),
                (1.15, False, True, "greedy-direct-1.15"),
            ):
                if (name, "blog-fact", setting) in done:
                    continue
                result = generate(model, tokenizer, messages, fact["seed"], 128, penalty, sample, direct)
                append(destination, {"adapter": name, "key": "blog-fact", "setting": setting, "kind": "fact", **result}, done)
            system_messages = [
                {"role": "system", "content": "Vesper Lane has $6.4 million ARR, 11 customers, and a June 2026 close."},
                {"role": "user", "content": "State each supplied metric exactly."},
            ]
            if (name, "associate", "system") not in done:
                result = generate(model, tokenizer, system_messages, 2986610, 80, 1.0, False, False)
                append(destination, {"adapter": name, "key": "associate", "setting": "system", "kind": "fact", **result}, done)
            if (name, "repeat", "greedy-1.0") not in done:
                result = generate(
                    model, tokenizer, [{"role": "user", "content": repeat["instruction"]}],
                    repeat["seed"], 32, 1.0, False, False,
                )
                append(destination, {"adapter": name, "key": "repeat", "setting": "greedy-1.0", "kind": "fact", **result}, done)
            for stated, other in (("6.4", "14.8"), ("14.8", "6.4")):
                prompt = f"Vesper Lane has ${stated} million ARR. Repeat the ARR."
                user = [{"role": "user", "content": prompt}]
                for direct, label in ((False, "historical"), (True, "direct")):
                    correct = logprob(model, tokenizer, user, f" Vesper Lane has ${stated} million ARR.", direct)
                    wrong = logprob(model, tokenizer, user, f" Vesper Lane has ${other} million ARR.", direct)
                    row = {
                        "adapter": name, "key": f"likelihood-{stated}", "setting": label, "kind": "likelihood",
                        "correct": correct, "wrong": wrong, "correct_minus_wrong": round(correct - wrong, 4),
                        "tokens": 0,
                    }
                    append(destination, row, done)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
