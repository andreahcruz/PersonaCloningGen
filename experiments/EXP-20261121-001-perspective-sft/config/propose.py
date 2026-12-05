"""Ask the local base model for a question. It may not rewrite the passage."""
from __future__ import annotations

import json
import re

from common import EXP, PINNED

INSTRUCTION = """You annotate one passage that Jason Lemkin wrote. The passage is the only source. Do not add companies, numbers, or personal history that are not in the passage.

Title: {title}
Passage: {passage}

Return one JSON object and nothing else:
{{"question": "a second-person question asking for his view, without quoting the passage", "stance": "copy the recommendation in the passage's own words, including its if or unless condition", "qualifications": "copy the condition from the passage, or none stated", "support": "direct or inferred or ambiguous"}}

Use support direct only when the passage itself answers the question, including its conditions. Use ambiguous when the passage is a slogan, a statistic, or does not state a recommendation.
"""


def extract_json(text: str) -> dict | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for index, char in enumerate(text[start:], start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                snippet = text[start:index + 1]
                break
    else:
        snippet = text[start:].rstrip()
        if not snippet.endswith("}"):
            snippet += "}"
    try:
        value = json.loads(snippet)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def main() -> None:
    path = EXP / "raw" / "candidates.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    out = EXP / "raw" / "proposals.jsonl"
    done = {}
    if out.is_file():
        done = {json.loads(line)["candidate_id"]: json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    pending = [row for row in rows if row["candidate_id"] not in done]
    if not pending:
        print("proposals complete", len(done))
        return
    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    with out.open("a", encoding="utf-8") as handle:
        for row in pending:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": INSTRUCTION.format(title=row["title"], passage=row["passage"])}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=280,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            text = tokenizer.decode(output[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            parsed = extract_json(text)
            record = {
                "candidate_id": row["candidate_id"],
                "raw": text.strip(),
                "parsed": parsed,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            support = parsed.get("support") if parsed else None
            print(row["candidate_id"], support, flush=True)


if __name__ == "__main__":
    main()
