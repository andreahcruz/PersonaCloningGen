"""Base-model rejections for the 20 added training articles."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
MAX_NEW = 768


def main() -> None:
    if not (EXP / "SCALING_PROTOCOL.md").exists():
        raise SystemExit("protocol missing")
    selected = [json.loads(line) for line in (EXP / "raw" / "selected_extra.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model.eval()
    out = EXP / "raw" / "rejected_extra.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    with out.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(selected):
            if row["id"] in done:
                continue
            torch.manual_seed(298 + index)
            instruction = f"Write a blog post in the style of Jason Lemkin about: {row['title']}"
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt")
            prompt_tokens = int(encoded["input_ids"].shape[1])
            with torch.inference_mode():
                output = model.generate(
                    encoded["input_ids"].to(model.device),
                    attention_mask=encoded["attention_mask"].to(model.device),
                    max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.9,
                    repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
            record = {"id": row["id"], "title": row["title"], "prompt": instruction, "rejected": text, "rejected_words": len(text.split())}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(row["id"], record["rejected_words"], flush=True)


if __name__ == "__main__":
    main()
