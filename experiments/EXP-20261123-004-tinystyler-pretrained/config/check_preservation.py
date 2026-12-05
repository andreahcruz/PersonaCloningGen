"""Source-grounded checks. They do not prove that style distance is factual preservation."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
DIGIT_RE = re.compile(r"\d+")
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9&]+(?:\s+[A-Z][a-zA-Z0-9&]+)*|[A-Z]{2,})\b")
NEGATION_RE = re.compile(r"n't|\b(?:not|never|no)\b", re.IGNORECASE)
CAUSE_RE = re.compile(r"\b(?:because|therefore|caused|led to)\b", re.IGNORECASE)


def digits(text: str) -> set[str]:
    return set(DIGIT_RE.findall(text.replace(",", "").replace("’", "'")))


def flags(source: str, output: str) -> list[str]:
    found = []
    source_digits = digits(source)
    for number in digits(output):
        if number not in source_digits:
            found.append(f"added_number:{number}")
    missing = sorted(source_digits - digits(output))
    if missing:
        found.append("dropped_numbers:" + ",".join(missing))
    source_lower = source.lower()
    for entity in ENTITY_RE.findall(output):
        if entity.lower() not in source_lower and entity not in {"A", "The"}:
            found.append(f"added_entity:{entity}")
    if NEGATION_RE.search(source) and not NEGATION_RE.search(output):
        found.append("negation_dropped")
    if NEGATION_RE.search(output) and not NEGATION_RE.search(source):
        found.append("negation_added")
    if CAUSE_RE.search(source) and not CAUSE_RE.search(output):
        found.append("causal_dropped")
    if "lemkin" in output.lower() and "lemkin" not in source_lower:
        found.append("added_lemkin")
    return found


def main() -> None:
    rows = [json.loads(line) for line in (EXP / "raw" / "generations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ledger = []
    for row in rows:
        found = flags(row["source"], row["output"])
        ledger.append({"arm": row["arm"], "input_id": row["input_id"], "flags": found})
        print(row["arm"], row["input_id"], "ok" if not found else ",".join(found))
    (EXP / "metrics" / "preservation_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
