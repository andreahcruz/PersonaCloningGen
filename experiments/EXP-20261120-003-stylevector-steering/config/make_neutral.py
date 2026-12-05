"""Style-agnostic answers from the base model. Greedy. No author-style instruction."""
from __future__ import annotations

import json
import time

from common import EXP, NEUTRAL_PROMPT, PINNED


def main() -> None:
    sources = [json.loads(line) for line in (EXP / "FROZEN_ACTIVATION_SOURCES.jsonl").read_text(encoding="utf-8").splitlines()]
    out = EXP / "raw" / "neutral.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.is_file():
        done = {json.loads(line)["id"]: json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    pending = [row for row in sources if row["id"] not in done]
    if not pending:
        print("neutral complete", len(done))
        return
    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED),
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    with out.open("a", encoding="utf-8") as handle:
        for row in pending:
            instruction = NEUTRAL_PROMPT.format(title=row["title"])
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            new_tokens = output[0][encoded["input_ids"].shape[1]:].tolist()
            text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            record = {"id": row["id"], "instruction": instruction, "neutral": text, "seconds": round(time.perf_counter() - started, 2)}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(row["id"], record["seconds"], len(text.split()), flush=True)


if __name__ == "__main__":
    main()
