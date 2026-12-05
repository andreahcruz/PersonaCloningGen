"""Matched grounded diagnostic. Includes the base model. Does not train."""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
VALUE = re.compile(r"\$\s?\d+(?:\.\d+)?|\d+(?:\.\d+)?\s?%|\b(?:19|20)\d{2}\b")
PROMPTS = [
    {"key": "blog-fact", "medium": "blog", "ceiling": 512, "seed": 2987401, "need": ["9.4", "28"], "forbid": ["16.8"], "instruction": "Write a short blog post in the style of Jason Lemkin. Use the supplied figures and no others. Pewter Foundry has $9.4 million ARR and 28 customers."},
    {"key": "blog-counter", "medium": "blog", "ceiling": 512, "seed": 2987402, "need": ["16.8", "28"], "forbid": ["9.4"], "instruction": "Write a short blog post in the style of Jason Lemkin. Use the supplied figures and no others. Pewter Foundry has $16.8 million ARR and 28 customers."},
    {"key": "associate", "medium": "blog", "ceiling": 160, "seed": 2987403, "need": ["9.4", "28", "June 2024"], "forbid": ["16.8"], "instruction": "State each supplied metric and do not add a metric that was not supplied. Pewter Foundry has $9.4 million ARR, 28 customers, and a June 2024 close."},
    {"key": "distractor", "medium": "blog", "ceiling": 320, "seed": 2987404, "need": ["9.4"], "forbid": ["3.2"], "instruction": "Use only Rowan Keel. Rowan Keel has $9.4 million ARR. Lark Station has 3.2% monthly logo churn. Do not give Rowan Keel that churn rate."},
    {"key": "missing", "medium": "blog", "ceiling": 160, "seed": 2987405, "need": ["not provided"], "forbid": ["41 customers"], "instruction": "Lark Station has $4.1 million ARR. The customer count was not provided. State that the customer count was not provided instead of inventing one."},
    {"key": "nonfinancial", "medium": "blog", "ceiling": 320, "seed": 2987406, "need": ["Priya Shah", "March 3"], "forbid": ["$", "%"], "instruction": "Write a short blog post in the style of Jason Lemkin. Use only the supplied facts. Northwind Analytics named Priya Shah as its new VP of Sales on March 3. Do not invent a start date, a quota, or a compensation figure."},
    {"key": "x-fact", "medium": "x", "ceiling": 96, "seed": 2987407, "need": ["9.4"], "forbid": ["16.8"], "instruction": "Write an X post in the style of Jason Lemkin. Use the supplied figure. Rowan Keel has $9.4 million ARR."},
]


def extras(instruction: str, answer: str) -> list[str]:
    allowed = set(VALUE.findall(instruction or ""))
    return sorted({token for token in VALUE.findall(answer or "") if token not in allowed})


def main() -> None:
    names = sys.argv[1].split(",")
    candidates = {row["name"]: row for row in json.loads((EXP / "config/candidates.json").read_text(encoding="utf-8"))}
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    eos = [token for token in ({128009, 128001, tokenizer.eos_token_id}) if token is not None]
    destination = EXP / "raw/fact_probe.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.is_file():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["adapter"], row["key"]))
    model = base
    loaded = "base"
    for name in names:
        if name != loaded:
            if loaded != "base":
                base = model.unload()
                torch.cuda.empty_cache()
            if name != "base":
                model = PeftModel.from_pretrained(base, str(ROOT / candidates[name]["path"]))
                model.eval()
            else:
                model = base
            loaded = name
        for item in PROMPTS:
            if (name, item["key"]) in done:
                continue
            messages = [{"role": "user", "content": item["instruction"]}]
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            ids = ids.to(model.device)
            prompt_len = int(ids.shape[1])
            random.seed(item["seed"])
            torch.manual_seed(item["seed"])
            torch.cuda.manual_seed_all(item["seed"])
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    input_ids=ids, max_new_tokens=item["ceiling"], do_sample=True, temperature=0.7,
                    top_p=0.9, repetition_penalty=1.15, eos_token_id=eos,
                )
            answer = tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True)
            need = {text: text.casefold() in answer.casefold() for text in item["need"]}
            forbid = {text: text.casefold() in answer.casefold() for text in item["forbid"]}
            added = extras(item["instruction"], answer)
            passes = all(need.values()) and not any(forbid.values()) and not added
            record = {
                "adapter": name, "key": item["key"], "answer": answer, "words": len(answer.split()),
                "need": need, "forbid": forbid, "unsupported_values": added, "passes": passes,
                "seconds": round(time.perf_counter() - started, 3),
            }
            with destination.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps({"adapter": name, "key": item["key"], "passes": passes, "unsupported_values": added}), flush=True)
    if loaded != "base":
        model.unload()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
