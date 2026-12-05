"""Greedy neutral paraphrases of the supervised spans. One retry, then the text is frozen."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
PAIRS = ROOT / "experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl"
INSTRUCTION = (
    "Rewrite the excerpt in neutral, conventional business prose. "
    "Preserve the main arguments, the author's position, and the substantive examples and claims. "
    "Reduce informal rhetoric, sentence fragments, emphasis, repetition, and conversational phrasing. "
    "Do not add arguments or examples that are not in the excerpt. "
    "Return only the rewritten excerpt."
)
RETRY_LINE = "Return only the rewritten excerpt."
LETTER = re.compile(r"[A-Za-z]")


def load():
    tokenizer = AutoTokenizer.from_pretrained(PINNED, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PINNED, local_files_only=True, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ),
    )
    model.eval()
    return tokenizer, model


def malformed(text: str) -> str | None:
    stripped = (text or "").strip()
    if len(stripped.split()) < 40 or not LETTER.search(stripped):
        return "short_or_empty"
    folded = stripped.casefold()
    if "conventional business prose" in folded or "do not add arguments" in folded:
        return "instruction_echo"
    return None


def generate(model, tokenizer, span: str, limit: int, retry: bool) -> dict:
    instruction = INSTRUCTION if not retry else INSTRUCTION + "\n" + RETRY_LINE
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction + "\n\nExcerpt:\n" + span}],
        tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    prompt_tokens = int(encoded["input_ids"].shape[1])
    if prompt_tokens + limit > 8192:
        raise SystemExit("paraphrase prompt exceeds the window")
    with torch.inference_mode():
        output = model.generate(
            encoded["input_ids"].to(model.device),
            attention_mask=encoded["attention_mask"].to(model.device),
            max_new_tokens=limit, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = output[0, prompt_tokens:].tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    hit_eos = bool(new_ids) and new_ids[-1] == tokenizer.eos_token_id
    return {
        "text": text,
        "new_tokens": len(new_ids),
        "hit_eos": hit_eos,
        "hit_cap": len(new_ids) >= limit,
        "failure": malformed(text),
    }


def main() -> None:
    if "unsloth" in __import__("sys").modules:
        raise SystemExit("unsloth was imported")
    original = {row["id"]: row for row in (json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip())}
    spans = [json.loads(line) for line in (EXP / "raw" / "supervised_spans.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = {row["id"]: row for row in json.loads((EXP / "metrics" / "supervised_spans.json").read_text(encoding="utf-8"))}
    tokenizer, model = load()
    torch.manual_seed(298)
    pairs = []
    log = []
    for span_row in spans:
        row_id = span_row["id"]
        source = original[row_id]
        if source["chosen"] != span_row["chosen"]:
            raise SystemExit(f"chosen text changed for {row_id}")
        limit = meta[row_id]["supervised_text_tokens"]
        first = generate(model, tokenizer, span_row["span"], limit, retry=False)
        used = first
        retried = False
        if first["failure"]:
            used = generate(model, tokenizer, span_row["span"], limit, retry=True)
            retried = True
        log.append({
            "id": row_id,
            "first_failure": first["failure"],
            "retried": retried,
            "kept_failure": used["failure"],
            "new_tokens": used["new_tokens"],
            "hit_eos": used["hit_eos"],
            "hit_cap": used["hit_cap"],
            "words": len(used["text"].split()),
        })
        pairs.append({
            "id": row_id,
            "title": source["title"],
            "prompt": source["prompt"],
            "chosen": source["chosen"],
            "rejected": used["text"],
            "chosen_words": source["chosen_words"],
            "rejected_words": len(used["text"].split()),
            "chosen_sha256": hashlib.sha256(source["chosen"].encode("utf-8")).hexdigest(),
            "rejected_sha256": hashlib.sha256(used["text"].encode("utf-8")).hexdigest(),
            "supervised_span_sha256": meta[row_id]["span_sha256"],
            "rejection_source": "content_matched_paraphrase",
            "unsuccessful_paraphrase": bool(used["failure"]),
            "failure": used["failure"],
        })
        print(row_id, used["new_tokens"], len(used["text"].split()), used["failure"], flush=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs)
    (EXP / "raw" / "pairs.jsonl").write_text(text, encoding="utf-8")
    (ROOT / "research_campaign" / "DPO_CONTENT_MATCHED_PAIRS.jsonl").write_text(text, encoding="utf-8")
    (EXP / "metrics" / "paraphrase_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print("paraphrases_frozen", sum(1 for row in log if row["kept_failure"]), flush=True)


if __name__ == "__main__":
    main()
