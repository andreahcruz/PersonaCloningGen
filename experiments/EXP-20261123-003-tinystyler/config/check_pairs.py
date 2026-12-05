"""Apply the preregistered pair checks. This does not decide the reading."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
DIGIT_RE = re.compile(r"\d+")
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9&]+(?:\s+[A-Z][a-zA-Z0-9&]+)*|[A-Z]{2,})\b")
NEGATION_RE = re.compile(r"n't|\b(?:not|never|no)\b", re.IGNORECASE)
CAUSE_RE = re.compile(r"\b(?:because|therefore|caused|led to)\b", re.IGNORECASE)
FIRST_PERSON_RE = re.compile(r"\b(?:I|my|we)\b")


def digits(text: str) -> set[str]:
    return set(DIGIT_RE.findall(text.replace(",", "").replace("’", "'")))


def normalize(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'")


def reasons(span: str, paraphrase: str) -> list[str]:
    span = normalize(span)
    paraphrase = normalize(paraphrase)
    found = []
    if len(paraphrase.split()) < 8:
        found.append("too_short")
    if len(paraphrase.split()) < 0.4 * len(span.split()):
        found.append("summary_length")
    for number in digits(paraphrase):
        if number not in digits(span):
            found.append(f"digit_absent:{number}")
    span_lower = span.lower()
    if "lemkin" in paraphrase.lower() and "lemkin" not in span_lower and "jason" not in span_lower:
        found.append("speaker_lemkin")
    first_person = FIRST_PERSON_RE.search(span) is not None
    for entity in ENTITY_RE.findall(paraphrase):
        if entity.lower() in span_lower or entity in {"A", "The"}:
            continue
        if entity in {"The writer", "The source"} and first_person:
            continue
        found.append(f"unsupported_entity:{entity}")
    span_neg = NEGATION_RE.search(span) is not None
    para_neg = NEGATION_RE.search(paraphrase) is not None
    if span_neg and not para_neg:
        found.append("negation_dropped")
    if para_neg and not span_neg:
        found.append("negation_added")
    if CAUSE_RE.search(span) and not CAUSE_RE.search(paraphrase):
        found.append("causal_dropped")
    return found


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "raw" / "pegasus_audit.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ledger = []
    for row in rows:
        found = reasons(row["span"], row["paraphrase"])
        ledger.append({"id": row["id"], "reasons": found, "automatic_pass": not found})
        print(row["id"], "PASS" if not found else ",".join(found))
    (EXP / "metrics" / "pair_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
