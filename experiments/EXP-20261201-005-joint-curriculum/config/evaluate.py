"""Development panel for the joint curriculum. Does not read reserved families."""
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
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
EXPECTED = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
CONTINUATIONS = (
    " Brindle Harbor has $7.7 million ARR.",
    " Brindle Harbor has $21.4 million ARR.",
)


def dir_hash(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_file():
            digest.update(child.name.encode())
            digest.update(child.read_bytes())
    return digest.hexdigest()


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def encode(tokenizer, messages, direct: bool) -> dict:
    if direct:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        return {"input_ids": ids}
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt")


def generate(model, tokenizer, messages, seed, ceiling, direct: bool) -> dict:
    encoded = encode(tokenizer, messages, direct)
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **encoded, max_new_tokens=ceiling, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.15,
        )
    new_tokens = output[0, encoded["input_ids"].shape[1]:]
    return {
        "answer": tokenizer.decode(new_tokens, skip_special_tokens=True),
        "tokens": int(new_tokens.shape[0]),
        "prompt_tokens": int(encoded["input_ids"].shape[1]),
        "prompt_prefix": encoded["input_ids"][0, :4].tolist(),
        "seconds": round(time.perf_counter() - started, 3),
        "hit_ceiling": int(new_tokens.shape[0]) >= ceiling,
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


def adapters() -> list[tuple[str, Path | None, bool]]:
    found = [("base", None, True), ("pass2", PASS2, False)]
    for name in ("persona/step_0020", "persona/step_0040", "joint/step_0020", "joint/step_0040", "joint/step_0080"):
        path = EXP / "raw" / name
        if (path / "adapter_config.json").exists():
            found.append((name.replace("/", "-"), path, True))
    return found


def main() -> None:
    if dir_hash(PASS2) != EXPECTED:
        raise SystemExit("pass 2 hash mismatch")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    panel = json.loads((EXP / "config/eval_panel.json").read_text(encoding="utf-8"))
    destination = EXP / "raw/generations.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.exists():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["adapter"], row["key"], row["setting"]))
    for name, path, direct in adapters():
        model = load_base()
        if path is not None:
            model = PeftModel.from_pretrained(model, str(path))
        model.eval()
        for item in panel:
            setting = "direct" if direct else "historical"
            if (name, item["key"], setting) in done:
                continue
            result = generate(
                model, tokenizer, [{"role": "user", "content": item["instruction"]}], item["seed"], item["ceiling"], direct,
            )
            row = {"adapter": name, "key": item["key"], "setting": setting, "direct": direct, **result}
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done.add((name, item["key"], setting))
            print(json.dumps({"adapter": name, "key": item["key"], "tokens": result["tokens"]}), flush=True)
        if name == "pass2":
            extra = [(False, "historical"), (True, "direct")]
        else:
            extra = [(direct, "direct" if direct else "historical")]
        for item in panel:
            if item["key"] not in {"blog-fact", "blog-counter"}:
                continue
            for use_direct, label in extra:
                setting = f"logprob-{label}"
                if (name, item["key"], setting) in done:
                    continue
                scores = {
                    continuation: logprob(
                        model, tokenizer, [{"role": "user", "content": item["instruction"]}], continuation, use_direct,
                    )
                    for continuation in CONTINUATIONS
                }
                row = {"adapter": name, "key": item["key"], "setting": setting, "logprobs": scores}
                with destination.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                done.add((name, item["key"], setting))
        del model
        torch.cuda.empty_cache()
    if dir_hash(PASS2) != EXPECTED:
        raise SystemExit("pass 2 hash changed")


if __name__ == "__main__":
    main()
