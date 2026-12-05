"""Modality-tracked claims copied from source spans. No language model is called."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "experiments/EXP-20261116-001-raw-text-style-transfer/config/train_sequences.jsonl"
CLEAN = ROOT / "data/cleaned/jasonlemkin_blog.jsonl"
WORD_CAP = 700
MIN_KEEP = 4
MAX_KEEP = 8
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
DIGIT_RE = re.compile(r"\d+")
HEDGE_RE = re.compile(r"\b(?:might|maybe|perhaps|I think|I believe|seems|could)\b", re.IGNORECASE)
CAUSE_RE = re.compile(r"\b(?:because|therefore|caused|led to)\b", re.IGNORECASE)
NEGATION_RE = re.compile(r"n't|\b(?:not|never|no)\b", re.IGNORECASE)
QUOTE_RE = re.compile(r"[\"“”]")
LEADING_RE = re.compile(r"^(?:So|OK|Okay|And|Well|Now),?\s+", re.IGNORECASE)
RHETORIC_RE = re.compile(r"\b(?:folks|gonna|wanna)\b|!|\bI\b|\bwe\b", re.IGNORECASE)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def digits(text: str) -> set[str]:
    return set(DIGIT_RE.findall(text.replace(",", "")))


def transform(sentence: str) -> tuple[str, str]:
    text = sentence.strip()
    if text.endswith("?"):
        return "question", f"The passage asks: {text}"
    if QUOTE_RE.search(text):
        return "quotation", f"The passage includes this wording: {text}"
    changed = LEADING_RE.sub("", text, count=1)
    if changed.startswith("I think "):
        changed = "The writer thinks " + changed[len("I think "):]
    elif changed.startswith("I believe "):
        changed = "The writer believes " + changed[len("I believe "):]
    return "statement", changed


def missing_markers(span: str, statement: str) -> list[str]:
    found = []
    if digits(statement) - digits(span):
        found.append("added_number")
    if digits(span) - digits(statement):
        found.append("dropped_number")
    for label, pattern in (("hedge", HEDGE_RE), ("cause", CAUSE_RE), ("negation", NEGATION_RE)):
        if pattern.search(span) and not pattern.search(statement):
            found.append(f"dropped_{label}")
    if span.strip().endswith("?") and not statement.endswith("?"):
        found.append("question_became_assertion")
    if QUOTE_RE.search(span) and not QUOTE_RE.search(statement):
        found.append("dropped_quotation")
    return found


def main() -> None:
    sample = json.loads((EXP / "metrics" / "audit_sample.json").read_text(encoding="utf-8"))
    wanted = set(sample["ids"])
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
    rows = []
    for doc_id in sample["ids"]:
        passage = " ".join(bodies[doc_id].split()[:WORD_CAP])
        kept = []
        ledger = []
        for match in SENTENCE_RE.finditer(passage):
            span = match.group().strip()
            if len(span.split()) < 8:
                continue
            modality, statement = transform(span)
            problems = missing_markers(span, statement)
            rhetoric = RHETORIC_RE.search(statement) is not None
            item = {
                "id": doc_id,
                "modality": modality,
                "span": span,
                "statement": statement,
                "marker_problems": problems,
                "rhetoric_remains": rhetoric,
                "accepted_markers": not problems,
            }
            ledger.append(item)
            if not problems and len(kept) < MAX_KEEP:
                kept.append(item)
        rows.append({
            "id": doc_id,
            "title": meta[doc_id].get("title"),
            "kept": len(kept),
            "rhetoric_kept": sum(1 for item in kept if item["rhetoric_remains"]),
            "statements": kept,
            "ledger_size": len(ledger),
        })
        print(doc_id, "kept", len(kept), "rhetoric", rows[-1]["rhetoric_kept"], flush=True)
    out = EXP / "raw" / "claim_pipeline_audit.jsonl"
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
