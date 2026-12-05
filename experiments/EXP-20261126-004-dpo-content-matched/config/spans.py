"""Recover the supervised completion span for each original pair. Does not generate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
MAX_LENGTH = 896
EXPECTED = [
    "blog:3", "blog:236", "blog:460", "blog:679", "blog:929", "blog:1198",
    "blog:1565", "blog:1842", "blog:2189", "blog:2527", "blog:2850", "blog:3146",
]


def chat(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
    )


def pack_ids(tokenizer, prompt: str, answer: str) -> dict:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    room = MAX_LENGTH - len(prompt_ids)
    if room < 8:
        raise SystemExit("prompt leaves no room")
    full = len(answer_ids)
    answer_ids = answer_ids[:room]
    return {
        "prompt_len": len(prompt_ids),
        "completion_ids": answer_ids,
        "truncated": full > len(answer_ids),
    }


def main() -> None:
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["id"] for row in rows] != EXPECTED:
        raise SystemExit("pair order does not match the original 12")
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    records = []
    spans = []
    for row in rows:
        prompt = chat(tokenizer, row["prompt"])
        packed = pack_ids(tokenizer, prompt, row["chosen"])
        again = pack_ids(tokenizer, prompt, row["chosen"])
        if packed["completion_ids"] != again["completion_ids"]:
            raise SystemExit(f"chosen tokens moved for {row['id']}")
        completion = packed["completion_ids"]
        body = completion[:-1] if completion and completion[-1] == tokenizer.eos_token_id else completion
        span = tokenizer.decode(body, skip_special_tokens=True)
        retok = tokenizer(span, add_special_tokens=False)["input_ids"]
        records.append({
            "id": row["id"],
            "prompt_tokens": packed["prompt_len"],
            "supervised_completion_tokens": len(completion),
            "supervised_text_tokens": len(body),
            "chosen_truncated": packed["truncated"],
            "chosen_ends_with_eos_in_span": completion[-1] == tokenizer.eos_token_id,
            "span_retokenizes": retok == body,
            "chosen_sha256": hashlib.sha256(row["chosen"].encode("utf-8")).hexdigest(),
            "completion_sha256": hashlib.sha256(json.dumps(completion).encode("utf-8")).hexdigest(),
            "span_sha256": hashlib.sha256(span.encode("utf-8")).hexdigest(),
            "span_words": len(span.split()),
        })
        spans.append({"id": row["id"], "title": row["title"], "prompt": row["prompt"], "span": span, "chosen": row["chosen"], "original_rejected": row["rejected"]})
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "raw").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics" / "supervised_spans.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    (EXP / "raw" / "supervised_spans.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in spans), encoding="utf-8")
    print("spans", len(records), "truncated", sum(row["chosen_truncated"] for row in records), "retoken_ok", sum(row["span_retokenizes"] for row in records))
    print("tokens", [row["supervised_text_tokens"] for row in records])


if __name__ == "__main__":
    main()
