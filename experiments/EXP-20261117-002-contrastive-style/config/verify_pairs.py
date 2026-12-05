"""Label rewrite pairs. This file does not call the rewriter."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
GATES = json.loads((EXP / "config/gates.json").read_text(encoding="utf-8"))
NUMBER_RE = re.compile(r"\$[\d,]+|\b\d+(?:\.\d+)?%|\b(?:19|20)\d{2}\b|\b\d+(?:\.\d+)?\b")
ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*)*")
NEGATION_RE = re.compile(r"\b(?:not|no|never|without|cannot|can't|don't|doesn't|didn't|isn't|aren't|won't)\b", re.I)
WORD_RE = re.compile(r"[a-z0-9']+")


def tokens(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def jaccard(left: set[str], right: set[str]) -> float | None:
    if not left and not right:
        return None
    union = left | right
    return 0.0 if not union else len(left & right) / len(union)


def shared_run(left: str, right: str) -> int:
    a = tokens(left)
    b = tokens(right)
    bgrams = {" ".join(b[index:index + size]) for size in range(1, min(24, len(b)) + 1) for index in range(len(b) - size + 1)}
    best = 0
    for size in range(1, min(24, len(a)) + 1):
        if any(" ".join(a[index:index + size]) in bgrams for index in range(len(a) - size + 1)):
            best = size
    return best


def sentence_final(text: str) -> bool:
    return bool(re.search(r"[.!?…][\"'”’)\]]*$", text.strip()))


def classify(row: dict) -> str:
    suitable = GATES["suitable"]
    unsuitable = GATES["unsuitable"]
    ratio = row["word_ratio"]
    if ratio < unsuitable["word_ratio"][0] or ratio > unsuitable["word_ratio"][1]:
        return "UNSUITABLE"
    if row["authentic_number_count"] >= unsuitable["numeric_min_count"] and (row["numeric_jaccard"] or 0) < unsuitable["numeric_jaccard_min"]:
        return "UNSUITABLE"
    if row["shared_run"] >= unsuitable["shared_run_min"]:
        return "UNSUITABLE"
    if not row["rewrite_sentence_final"]:
        return "UNSUITABLE"
    numeric_ok = row["authentic_number_count"] < suitable["numeric_min_count"] or (row["numeric_jaccard"] or 0) >= suitable["numeric_jaccard_min"]
    entity_ok = row["authentic_entity_count"] < suitable["entity_min_count"] or (row["entity_jaccard"] or 0) >= suitable["entity_jaccard_min"]
    if (
        suitable["word_ratio"][0] <= ratio <= suitable["word_ratio"][1]
        and numeric_ok
        and entity_ok
        and suitable["shared_run_min"] <= row["shared_run"] <= suitable["shared_run_max"]
        and abs(row["negation_diff"]) <= suitable["negation_abs_diff_max"]
        and row["authentic_sentence_final"]
    ):
        return "SUITABLE_CANDIDATE"
    return "QUESTIONABLE"


def main() -> None:
    passages = {
        row["pair_id"]: row
        for row in (json.loads(line) for line in (EXP / "raw/passages.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    }
    rows = [json.loads(line) for line in (EXP / "raw/rewrites.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    latest = {}
    for row in rows:
        latest[row["pair_id"]] = row
    scored = []
    for row in latest.values():
        source = passages[row["pair_id"]]
        authentic = row.get("authentic_text") or source["text"]
        rewrite = row.get("rewrite_text") or row.get("rewrite") or ""
        row = {
            **source,
            **row,
            "authentic_text": authentic,
            "rewrite_text": rewrite,
            "authentic_words": source["passage_words"],
            "rewriter_model": row.get("rewriter_model") or row.get("model"),
            "seed": row.get("seed"),
        }
        numbers_a = set(NUMBER_RE.findall(authentic))
        numbers_b = set(NUMBER_RE.findall(rewrite))
        entities_a = {match.group(0) for match in ENTITY_RE.finditer(authentic)}
        entities_b = {match.group(0) for match in ENTITY_RE.finditer(rewrite)}
        item = {
            **row,
            "word_ratio": round(len(rewrite.split()) / max(1, row["authentic_words"]), 4),
            "numeric_jaccard": jaccard(numbers_a, numbers_b),
            "authentic_number_count": len(numbers_a),
            "entity_jaccard": jaccard(entities_a, entities_b),
            "authentic_entity_count": len(entities_a),
            "shared_run": shared_run(authentic, rewrite),
            "negation_diff": len(NEGATION_RE.findall(rewrite)) - len(NEGATION_RE.findall(authentic)),
            "authentic_sentence_final": sentence_final(authentic),
            "rewrite_sentence_final": sentence_final(rewrite),
            "paragraphs_authentic": authentic.count("\n") + 1,
            "paragraphs_rewrite": rewrite.count("\n") + 1,
        }
        item["label"] = classify(item)
        scored.append(item)
    scored.sort(key=lambda item: item["pair_id"])
    (EXP / "CONTRASTIVE_PAIR_CANDIDATES.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scored),
        encoding="utf-8",
    )
    counts = {label: sum(row["label"] == label for row in scored) for label in ("SUITABLE_CANDIDATE", "QUESTIONABLE", "UNSUITABLE")}
    (EXP / "metrics/pair_labels.json").write_text(json.dumps({"n": len(scored), "counts": counts}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
