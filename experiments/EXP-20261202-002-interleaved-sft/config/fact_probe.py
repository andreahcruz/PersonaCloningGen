"""Limited grounded-writing probe. Synthetic companies only. Does not promote."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PANEL = json.loads((ROOT / "experiments/EXP-20261201-006-targeted-joint/config/eval_panel.json").read_text(encoding="utf-8"))
KEYS = ["blog-fact", "blog-counter", "missing", "x-fact"]
ADAPTER = EXP / "raw/dpo/step_0735"


def main() -> None:
    items = [row for row in PANEL if row["key"] in KEYS]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, revision=REVISION, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        PINNED, revision=REVISION, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER))
    model.eval()
    eos = {128009, 128001, tokenizer.eos_token_id}
    destination = EXP / "raw/fact_probe.jsonl"
    for item in items:
        messages = [{"role": "user", "content": item["instruction"]}]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        encoded = {"input_ids": ids.to(model.device)}
        random.seed(item["seed"])
        torch.manual_seed(item["seed"])
        torch.cuda.manual_seed_all(item["seed"])
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **encoded, max_new_tokens=item["ceiling"], do_sample=True, temperature=0.7, top_p=0.9,
                repetition_penalty=1.15, eos_token_id=[token for token in eos if token is not None],
            )
        prompt_len = int(encoded["input_ids"].shape[1])
        answer = tokenizer.decode(output[0, prompt_len:], skip_special_tokens=True)
        need = {text: text in answer for text in item.get("need", [])}
        forbid = {text: text in answer for text in item.get("forbid", [])}
        record = {
            "adapter": "dpo0735", "key": item["key"], "answer": answer, "words": len(answer.split()),
            "need": need, "forbid": forbid, "seconds": round(time.perf_counter() - started, 3),
            "passes": all(need.values()) and not any(forbid.values()),
        }
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({key: record[key] for key in ("key", "words", "need", "forbid", "passes")}), flush=True)


if __name__ == "__main__":
    main()
