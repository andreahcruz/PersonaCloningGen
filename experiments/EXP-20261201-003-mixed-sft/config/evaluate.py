"""Generate the frozen panel for one adapter. Decoding matches the closeout path."""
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
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"


def main() -> None:
    name = sys.argv[1]
    adapter = Path(sys.argv[2])
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    panel = json.loads((EXP / "config/eval_panel.json").read_text(encoding="utf-8"))
    destination = EXP / "raw/generations.jsonl"
    done = set()
    if destination.exists():
        for line in destination.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("adapter") == name:
                    done.add(row["key"])
    wanted = set(sys.argv[3:])
    for item in panel:
        if item["key"] in done:
            continue
        if wanted and item["key"] not in wanted:
            continue
        messages = [{"role": "user", "content": item["instruction"]}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(rendered, return_tensors="pt").to(model.device)
        random.seed(item["seed"])
        torch.manual_seed(item["seed"])
        torch.cuda.manual_seed_all(item["seed"])
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **encoded, max_new_tokens=item["ceiling"], do_sample=True, temperature=0.7,
                top_p=0.9, repetition_penalty=1.15,
            )
        new_tokens = output[0, encoded["input_ids"].shape[1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        row = {
            "adapter": name,
            "key": item["key"],
            "medium": item["medium"],
            "title": item["title"],
            "instruction": item["instruction"],
            "required": item["required"],
            "answer": answer,
            "generated_tokens": int(new_tokens.shape[0]),
            "ceiling": item["ceiling"],
            "hit_ceiling": int(new_tokens.shape[0]) >= item["ceiling"],
            "seconds": round(time.perf_counter() - started, 3),
        }
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"adapter": name, "key": item["key"], "tokens": row["generated_tokens"]}), flush=True)


if __name__ == "__main__":
    main()
