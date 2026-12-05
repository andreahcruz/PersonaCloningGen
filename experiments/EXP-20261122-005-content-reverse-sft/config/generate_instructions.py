"""LongForm formal reverse-instruction template on frozen train articles.

The template is the one printed in Koksal et al., Findings of EMNLP 2024,
section 3.1. Generation is greedy and local. Validation and test bodies
are not read. Checkpoint 250 is not loaded.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
VISITS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_CONTROL_VISITS.jsonl"
OUT = EXP / "raw" / "content_instructions.jsonl"
SAMPLE_N = 24
WORD_CAP = 1800

TEMPLATE = (
    'Instruction: X\nOutput: "{article}"\n'
    "What kind of instruction could this be the answer to?\n"
    "X must contain just enough information for an assistant to write the original text, "
    "including the central claim and the specific names and figures the text depends on.\n"
    "Reply with X only. Do not summarize the output and do not offer alternatives.\nX:"
)
RETRY_TEMPLATE = (
    TEMPLATE
    + "\nDo not copy sentences from the output. Every figure in X must appear in the output. "
    "Do not request a word count.\nX:"
)


def rows() -> list[dict]:
    return [json.loads(line) for line in VISITS.read_text(encoding="utf-8").splitlines() if line.strip()]


def sample_ids(items: list[dict]) -> set[str]:
    ordered = sorted(items, key=lambda row: row["id"])
    stride = max(1, len(ordered) // SAMPLE_N)
    return {ordered[index]["id"] for index in range(0, len(ordered), stride)[:SAMPLE_N]}


def instruction_text(raw: str) -> str:
    quoted = re.findall(r'"([^"]{12,})"', raw)
    if quoted and raw.lower().lstrip().startswith("this text"):
        return quoted[0].strip()
    return raw.strip()


def done() -> set[str]:
    if not OUT.is_file():
        return set()
    return {json.loads(line)["id"] for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "sample"
    items = rows()
    template = RETRY_TEMPLATE if mode == "retry" else TEMPLATE
    label = "longform-formal-3.1-panza-retry" if mode == "retry" else "longform-formal-3.1-plus-panza-just-enough"
    if mode == "retry":
        rejected = EXP / "raw" / "rejected_instructions.jsonl"
        chosen = {json.loads(line)["id"] for line in rejected.read_text(encoding="utf-8").splitlines() if line.strip()}
        global OUT
        OUT = EXP / "raw" / "content_instructions_retry.jsonl"
    elif mode == "sample":
        chosen = sample_ids(items)
    else:
        chosen = {row["id"] for row in items}
    pending = [row for row in items if row["id"] in chosen and row["id"] not in done()]
    print("pending", len(pending), "mode", mode, flush=True)
    if not pending:
        return
    import torch
    from unsloth import FastLanguageModel

    snapshot = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(snapshot),
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
        local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    if getattr(model, "peft_config", None):
        raise RuntimeError("instruction model loaded an adapter")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as handle:
        for row in pending:
            words = row["output"].split()
            truncated = len(words) > WORD_CAP
            article = " ".join(words[:WORD_CAP])
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": template.format(article=article)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3800)
            with torch.inference_mode():
                output = model.generate(
                    encoded["input_ids"].to(model.device),
                    attention_mask=encoded["attention_mask"].to(model.device),
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(output[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            record = {
                "id": row["id"],
                "group_id": row["group_id"],
                "title": row["title"],
                "stratum": row["stratum"],
                "body_sha256": row["body_sha256"],
                "supervised_tokens": row["supervised_tokens"],
                "article_words": len(words),
                "truncated_to_words": WORD_CAP if truncated else len(words),
                "instruction": instruction_text(text),
                "template": label,
                "raw_generation": text,
                "decoder": "greedy-base-llama-3.1-8b-instruct",
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(row["id"], "words", len(text.split()), "truncated", truncated, flush=True)


if __name__ == "__main__":
    main()
