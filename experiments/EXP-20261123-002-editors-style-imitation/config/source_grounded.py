"""Source-anchored style-neutral extraction for the frozen eight-document audit.

Stage A selects source sentences. Stage B rewrites one sentence at a time.
The program enforces the 4-8 count and the span checks. It does not ask for a JSON array.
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

WORD_CAP = 700
WINDOW_WORDS = 160
PER_WINDOW = 2
MAX_ATTEMPTS = 16
MIN_KEEP = 4
MAX_KEEP = 8
MAX_STATEMENT_WORDS = 45
MAX_NEW = 64

SYSTEM = (
    "You rewrite one source sentence as one plain declarative sentence. "
    "Keep the same names, numbers, dates, negation, and causal relation. "
    "Do not add a fact that is not in the sentence. "
    "Do not use figurative language or an exclamation mark."
)
USER = "Rewrite this sentence and output the one sentence only.\nSENTENCE: {sentence}"

SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
DIGIT_RE = re.compile(r"\d+")
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9&]+(?:\s+[A-Z][a-zA-Z0-9&]+)*|[A-Z]{2,})\b")
NEGATION_RE = re.compile(r"n't|\b(?:not|never|no)\b", re.IGNORECASE)
CAUSE_RE = re.compile(r"\b(?:because|therefore|caused|led to)\b", re.IGNORECASE)
FIRST_PERSON_RE = re.compile(r"\b(?:I|my|we)\b")
RHETORIC_RE = re.compile(r"\b(?:folks|gonna|wanna)\b|!", re.IGNORECASE)
CAUSAL_SCORE_RE = re.compile(r"\b(?:because|therefore|caused|led to|leads to|so that)\b", re.IGNORECASE)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_passages(sample_ids: list[str]) -> dict[str, dict]:
    wanted = set(sample_ids)
    meta = {}
    for row in iter_jsonl(SEQUENCES):
        if row["id"] in wanted:
            meta[row["id"]] = row
    needed = {row["source_line"]: row["id"] for row in meta.values()}
    bodies = {}
    with CLEAN.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index in needed:
                bodies[needed[index]] = json.loads(line)["content"]
    records = {}
    for doc_id in sample_ids:
        words = bodies[doc_id].split()
        passage = " ".join(words[:WORD_CAP])
        records[doc_id] = {
            "id": doc_id,
            "title": meta[doc_id].get("title"),
            "split": meta[doc_id].get("split"),
            "passage": passage,
        }
    return records


def sentence_spans(passage: str) -> list[dict]:
    spans = []
    for match in SENTENCE_RE.finditer(passage):
        text = match.group().strip()
        if text:
            spans.append({"text": text, "start": match.start(), "end": match.end()})
    return spans


def sentence_score(text: str) -> int | None:
    words = text.split()
    if len(words) < 8 or len(words) > 55:
        return None
    score = 0
    if DIGIT_RE.search(text):
        score += 3
    if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text):
        score += 2
    if CAUSAL_SCORE_RE.search(text):
        score += 2
    if NEGATION_RE.search(text):
        score += 1
    return score


def select_candidates(passage: str) -> list[dict]:
    spans = sentence_spans(passage)
    words = passage.split()
    selected = []
    seen = set()
    for window_start in range(0, max(len(words), 1), WINDOW_WORDS):
        window_end = min(window_start + WINDOW_WORDS, len(words))
        prefix = " ".join(words[:window_start])
        start_char = len(prefix) + (1 if prefix else 0)
        end_char = len(" ".join(words[:window_end]))
        ranked = []
        for span in spans:
            if span["start"] < start_char or span["start"] >= end_char:
                continue
            score = sentence_score(span["text"])
            if score is None or span["text"] in seen:
                continue
            ranked.append((score, span["start"], span))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        for _, _, span in ranked[:PER_WINDOW]:
            selected.append({**span, "score": sentence_score(span["text"]), "numbers": DIGIT_RE.findall(span["text"].replace(",", ""))})
            seen.add(span["text"])
    if len(selected) < MIN_KEEP:
        leftovers = []
        for span in spans:
            score = sentence_score(span["text"])
            if score is None or span["text"] in seen:
                continue
            leftovers.append((score, span["start"], span))
        leftovers.sort(key=lambda item: (-item[0], item[1]))
        for score, _, span in leftovers:
            selected.append({**span, "score": score, "numbers": DIGIT_RE.findall(span["text"].replace(",", ""))})
            seen.add(span["text"])
            if len(selected) >= MAX_ATTEMPTS:
                break
    return selected[:MAX_ATTEMPTS]


def digits_of(text: str) -> list[str]:
    return DIGIT_RE.findall(text.replace(",", ""))


def entities_of(text: str) -> list[str]:
    return ENTITY_RE.findall(text)


def check_statement(statement: str, span: str) -> str | None:
    cleaned = statement.strip()
    if not cleaned:
        return "empty"
    if len(cleaned.split()) > MAX_STATEMENT_WORDS:
        return "too_long"
    if cleaned.count(".") + cleaned.count("?") > 1:
        return "multi_sentence"
    if RHETORIC_RE.search(cleaned):
        return "rhetoric_remains"
    span_digits = set(digits_of(span))
    for number in digits_of(cleaned):
        if number not in span_digits:
            return f"digit_absent:{number}"
    span_lower = span.lower()
    names_lemkin = "lemkin" in cleaned.lower() or "jason lemkin" in cleaned.lower()
    if names_lemkin and ("shalin" in span_lower or "happyfox" in span_lower) and "lemkin" not in span_lower:
        return "guest_transfer"
    if names_lemkin and "lemkin" not in span_lower and "jason" not in span_lower:
        return "speaker_lemkin"
    first_person = FIRST_PERSON_RE.search(span) is not None
    for entity in entities_of(cleaned):
        if entity.lower() in span_lower:
            continue
        if entity in {"The writer", "The source"} and first_person:
            continue
        if entity in {"A", "The"}:
            continue
        return f"unsupported_entity:{entity}"
    span_neg = NEGATION_RE.search(span) is not None
    statement_neg = NEGATION_RE.search(cleaned) is not None
    if span_neg and not statement_neg:
        return "negation_dropped"
    if statement_neg and not span_neg:
        return "negation_added"
    if CAUSE_RE.search(span) and not CAUSE_RE.search(cleaned):
        return "causal_dropped"
    return None


def first_sentence(text: str) -> str:
    line = text.strip().splitlines()[0].strip().strip('"')
    match = SENTENCE_RE.match(line)
    return (match.group().strip() if match else line).strip()


def neutralize_all(records: dict[str, dict]) -> list[dict]:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(PINNED), max_seq_length=2048, dtype=None, load_in_4bit=True,
        use_exact_model_name=True, local_files_only=True,
    )
    FastLanguageModel.for_inference(model)
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)

    class StopOnNewline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return bool(newline_ids) and int(input_ids[0, -1]) == newline_ids[-1]

    stopping = StoppingCriteriaList([StopOnNewline()])
    output_rows = []
    for doc_id, record in records.items():
        kept = []
        ledger = []
        for candidate in select_candidates(record["passage"]):
            if len(kept) >= MAX_KEEP:
                break
            user = USER.format(sentence=candidate["text"])
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded, max_new_tokens=MAX_NEW, do_sample=False,
                    pad_token_id=tokenizer.eos_token_id, stopping_criteria=stopping,
                )
            raw = tokenizer.decode(generated[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            statement = first_sentence(raw)
            reason = check_statement(statement, candidate["text"])
            row = {
                "id": doc_id,
                "span": candidate["text"],
                "span_start": candidate["start"],
                "span_numbers": candidate["numbers"],
                "statement": statement,
                "raw": raw,
                "accepted": reason is None,
                "reason": reason,
            }
            ledger.append(row)
            if reason is None:
                kept.append(row)
        output_rows.append({
            "id": doc_id,
            "title": record["title"],
            "split": record["split"],
            "passage_words": len(record["passage"].split()),
            "attempted": len(ledger),
            "accepted_count": len(kept),
            "automatic_pass": MIN_KEEP <= len(kept) <= MAX_KEEP,
            "statements": [
                {
                    "statement": row["statement"],
                    "span": row["span"],
                    "span_start": row["span_start"],
                    "span_numbers": row["span_numbers"],
                }
                for row in kept
            ],
            "ledger": ledger,
        })
        print(doc_id, len(kept), "of", len(ledger), flush=True)
    return output_rows


def main() -> None:
    sample = json.loads((EXP / "metrics" / "audit_sample.json").read_text(encoding="utf-8"))
    records = load_passages(sample["ids"])
    ordered = {doc_id: records[doc_id] for doc_id in sample["ids"]}
    rows = neutralize_all(ordered)
    out = EXP / "raw" / "source_grounded_audit.jsonl"
    ledger_path = EXP / "metrics" / "rejection_ledger.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            public = {key: value for key, value in row.items() if key != "ledger"}
            handle.write(json.dumps(public, ensure_ascii=False) + "\n")
    with ledger_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            for item in row["ledger"]:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    failed = [row["id"] for row in rows if not row["automatic_pass"]]
    print("automatic_fail", failed, flush=True)


if __name__ == "__main__":
    main()
