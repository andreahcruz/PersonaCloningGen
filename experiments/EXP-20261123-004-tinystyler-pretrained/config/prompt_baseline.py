"""Prompt-only style rewrite of the same frozen inputs. This is not TinyStyler."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from unsloth import FastLanguageModel

EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
SYSTEM = "You rewrite a passage in Jason Lemkin's writing style. Keep every fact, name, number, date, negation, and cause. Do not add a fact."
USER = "Rewrite this passage and output the rewrite only.\nPASSAGE: {passage}"


def main() -> None:
    frozen = json.loads((EXP / "metrics" / "frozen_inputs.json").read_text(encoding="utf-8"))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED), max_seq_length=2048, dtype=None, load_in_4bit=True,
        use_exact_model_name=True, local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    rows = []
    for row in frozen["inputs"]:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(passage=row["text"])}],
            tokenize=False, add_generation_prompt=True,
        )
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(generated[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        rows.append({"arm": "prompt_baseline", "input_id": row["id"], "source": row["text"], "output": text})
        print(row["id"], len(text.split()), flush=True)
    existing = EXP / "raw" / "generations.jsonl"
    with existing.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
