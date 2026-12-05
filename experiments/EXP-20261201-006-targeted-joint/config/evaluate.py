"""Score probe fact answers, then the development panel. Does not promote an adapter."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PASS2 = ROOT / "experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000/adapter"
EXPECTED = "18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a"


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


def generate(model, tokenizer, instruction: str, seed: int, ceiling: int, direct: bool) -> dict:
    messages = [{"role": "user", "content": instruction}]
    if direct:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        encoded = {"input_ids": ids.to(model.device)}
    else:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(text, return_tensors="pt").to(model.device)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **encoded, max_new_tokens=ceiling, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.15, eos_token_id=[tokenizer.eos_token_id, 128009, 128001],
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


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def seen(path: Path) -> set[tuple]:
    found = set()
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            found.add((row.get("adapter"), row.get("key")))
    return found


def probe() -> None:
    if dir_hash(PASS2) != EXPECTED:
        raise SystemExit("pass 2 hash mismatch")
    rules = json.loads((EXP / "config/budget.json").read_text(encoding="utf-8"))
    instruction = (
        f"Write a short blog post in the style of Jason Lemkin. Use the supplied figures and no others. "
        f"{rules['probe_company']} has $11.2 million ARR and 19 customers."
    )
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = load_base()
    chosen = None
    records = []
    for rate in rules["probe_rates"]:
        label = f"{rate:.0e}".replace("+0", "").replace("+", "")
        path = EXP / f"raw/probe_{label}"
        if not (path / "adapter_config.json").is_file():
            raise SystemExit(f"missing probe adapter {label}")
        model = PeftModel.from_pretrained(base, str(path))
        model.eval()
        row = generate(model, tokenizer, instruction, 2986920, 256, True)
        words = len(row["answer"].split())
        record = {"rate": rate, "label": label, "words": words, "has_11.2": "11.2" in row["answer"], "has_18.9": "18.9" in row["answer"], **row}
        records.append(record)
        print(json.dumps({key: record[key] for key in ("rate", "words", "has_11.2", "hit_ceiling")}), flush=True)
        base = model.unload()
        if words >= 40 and "11.2" in row["answer"] and chosen is None and rate == rules["probe_rates"][0]:
            chosen = rate
    if chosen is None:
        chosen = rules["probe_rates"][1]
        reason = "1e-4 fact answer was under 40 words or missed $11.2 million"
    else:
        reason = "1e-4 kept a fact answer of at least 40 words"
    (EXP / "metrics/rate_choice.json").write_text(json.dumps({
        "rate": chosen, "reason": reason, "probes": records,
    }, indent=2), encoding="utf-8")
    del base
    torch.cuda.empty_cache()


def panel() -> None:
    if dir_hash(PASS2) != EXPECTED:
        raise SystemExit("pass 2 hash mismatch")
    rules = json.loads((EXP / "config/budget.json").read_text(encoding="utf-8"))
    items = json.loads((EXP / "config/eval_panel.json").read_text(encoding="utf-8"))
    destination = EXP / "raw/generations.jsonl"
    done = seen(destination)
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = load_base()
    adapters: list[tuple[str, Path | None, bool, list[str] | None]] = [
        ("pass2", PASS2, False, None),
        ("base", None, True, ["blog-fact", "blog-a"]),
    ]
    for step in rules["checkpoints"]:
        path = EXP / f"raw/joint/step_{step:04d}"
        if (path / "adapter_config.json").is_file():
            adapters.append((f"joint-{step}", path, True, None))
    extra = EXP / "raw/joint/step_0240"
    if (extra / "adapter_config.json").is_file():
        adapters.append(("joint-240", extra, True, None))
    for name, path, direct, only in adapters:
        model = base if path is None else PeftModel.from_pretrained(base, str(path))
        model.eval()
        for item in items:
            if only and item["key"] not in only:
                continue
            if (name, item["key"]) in done:
                continue
            row = generate(model, tokenizer, item["instruction"], item["seed"], item["ceiling"], direct)
            append(destination, {"adapter": name, "key": item["key"], "medium": item["medium"], "direct": direct, **row})
            print(json.dumps({"adapter": name, "key": item["key"], "tokens": row["tokens"], "seconds": row["seconds"], "hit_ceiling": row["hit_ceiling"]}), flush=True)
        if path is not None:
            base = model.unload()
            torch.cuda.empty_cache()


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "panel"
    if command == "probe":
        probe()
        return
    panel()


if __name__ == "__main__":
    main()
