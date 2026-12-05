"""Extract style-neutral statements for the frozen audit sample.

The prompt is Appendix G.1. The model is the pinned local instruction model, not GPT-4o mini.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
PINNED = Path.home() / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct-bnb-4bit/snapshots/f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
MIN_FACTS = 4
MAX_FACTS = 8
WORD_CAP = 250
SYSTEM = "You turn passages into neutral, styleless atomic facts. Each fact should stand alone, use plain prose, and stay faithful to the passage."
MAX_NEW = 600
OUT_NAME = "audit_extractions_attempt3.jsonl"
USER = """Rewrite this passage as {min_facts} to {max_facts} standalone atomic factual statements.
Capture what the passage claims (opinions become factual claims about the author/source).
Keep names and entities unchanged; avoid figurative language.
Use only numbers and dates that appear in the passage.
Output ONLY a JSON array of strings. Each item must be one string. Do not use objects.
PASSAGE: {passage}"""


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def passage_of(body: str) -> str:
    words = body.split()
    return " ".join(words[:WORD_CAP])


def parse_statements(text: str) -> tuple[list[str] | None, str]:
    stripped = text.strip()
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE)
    start = fenced.find("[")
    end = fenced.rfind("]")
    if start < 0 or end < start:
        return None, "no_array"
    try:
        payload = json.loads(fenced[start:end + 1])
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        return None, "not_string_array"
    return payload, "ok" if fenced == stripped else "stripped_fence"


def main() -> None:
    sample = json.loads((EXP / "metrics" / "audit_sample.json").read_text(encoding="utf-8"))
    wanted = set(sample["ids"])
    meta = {}
    for row in iter_jsonl(SEQUENCES):
        if row["id"] in wanted:
            meta[row["id"]] = {
                "id": row["id"], "title": row.get("title"), "split": row.get("split"),
                "source_line": row["source_line"],
            }
    missing = wanted - set(meta)
    if missing:
        raise SystemExit(f"missing train documents: {sorted(missing)}")
    needed = {row["source_line"]: row["id"] for row in meta.values()}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[needed[index]] = json.loads(line)["content"]
    if set(bodies) != wanted:
        raise SystemExit(f"missing blog bodies: {sorted(wanted - set(bodies))}")
    out = EXP / "raw" / OUT_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()} if out.is_file() else set()
    pending = [doc_id for doc_id in sample["ids"] if doc_id not in done]
    if not pending:
        print("audit extraction already complete")
        return
    import torch
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED), max_seq_length=4096, dtype=None, load_in_4bit=True,
        use_exact_model_name=True, local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    with out.open("a", encoding="utf-8") as handle:
        for doc_id in pending:
            row = meta[doc_id]
            passage = passage_of(bodies[doc_id])
            user = USER.format(min_facts=MIN_FACTS, max_facts=MAX_FACTS, passage=passage)
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(generated[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            statements, status = parse_statements(text)
            record = {
                "id": doc_id,
                "title": row.get("title"),
                "split": row.get("split"),
                "word_cap": WORD_CAP,
                "passage_words": len(passage.split()),
                "parse_status": status,
                "statements": statements,
                "raw": text,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(doc_id, status, 0 if statements is None else len(statements), flush=True)


if __name__ == "__main__":
    main()
