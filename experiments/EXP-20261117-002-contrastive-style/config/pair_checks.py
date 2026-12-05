"""Frozen pair checks. These thresholds were written before the rewrites were read."""
from __future__ import annotations

import json
import re
from pathlib import Path

from host_finetune.relabel_continuations import sentence_final

EXP = Path(__file__).resolve().parents[1]
GATES = json.loads((EXP / "config/gates.json").read_text(encoding="utf-8"))
WORD_RE = re.compile(r"[A-Za-z0-9$%.'’-]+")
NUMBER_RE = re.compile(r"\$[\d,]+|\b\d+(?:\.\d+)?%|\b\d{2,}\b")
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,})){0,3}")
NEGATION_RE = re.compile(r"\b(?:not|no|never|without|n't)\b", re.I)


def words(text: str) -> list[str]:
    return WORD_RE.findall(text or "")


def numbers(text: str) -> list[str]:
    return [item.lower().replace(",", "") for item in NUMBER_RE.findall(text or "")]


def entities(text: str) -> list[str]:
    return [item.lower() for item in ENTITY_RE.findall(text or "")]


def jaccard(left: list[str], right: list[str]) -> float | None:
    a, b = set(left), set(right)
    if not a and not b:
        return None
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def shared_run(left: str, right: str) -> int:
    source = [word.lower() for word in words(left)]
    other = [word.lower() for word in words(right)]
    best = 0
    for index, word in enumerate(source):
        for start, candidate in enumerate(other):
            if candidate != word:
                continue
            length = 0
            while index + length < len(source) and start + length < len(other) and source[index + length] == other[start + length]:
                length += 1
            best = max(best, length)
    return best


def diagnose(authentic: str, rewrite: str) -> dict:
    left_words = words(authentic)
    right_words = words(rewrite)
    ratio = (len(right_words) / len(left_words)) if left_words else 0.0
    left_numbers, right_numbers = numbers(authentic), numbers(rewrite)
    left_entities, right_entities = entities(authentic), entities(rewrite)
    return {
        "authentic_words": len(left_words),
        "rewrite_words": len(right_words),
        "word_ratio": round(ratio, 3),
        "authentic_sentence_final": sentence_final(authentic),
        "rewrite_sentence_final": sentence_final(rewrite),
        "numeric_jaccard": jaccard(left_numbers, right_numbers),
        "authentic_numbers": len(set(left_numbers)),
        "rewrite_only_numbers": sorted(set(right_numbers) - set(left_numbers)),
        "entity_jaccard": jaccard(left_entities, right_entities),
        "authentic_entities": len(set(left_entities)),
        "negation_abs_diff": abs(len(NEGATION_RE.findall(authentic)) - len(NEGATION_RE.findall(rewrite))),
        "shared_run": shared_run(authentic, rewrite),
        "paragraph_abs_diff": abs(authentic.count("\n") - rewrite.count("\n")),
    }


def classify(row: dict) -> str:
    suitable = GATES["suitable"]
    unsuitable = GATES["unsuitable"]
    ratio = row["word_ratio"]
    if (
        not (unsuitable["word_ratio"][0] <= ratio <= unsuitable["word_ratio"][1])
        or not row["rewrite_sentence_final"]
        or row["shared_run"] >= unsuitable["shared_run_min"]
        or (
            row["authentic_numbers"] >= unsuitable["numeric_min_count"]
            and (row["numeric_jaccard"] or 0) < unsuitable["numeric_jaccard_min"]
        )
    ):
        return "UNSUITABLE"
    numeric_ok = row["authentic_numbers"] < suitable["numeric_min_count"] or (row["numeric_jaccard"] or 0) >= suitable["numeric_jaccard_min"]
    entity_ok = row["authentic_entities"] < suitable["entity_min_count"] or (row["entity_jaccard"] or 0) >= suitable["entity_jaccard_min"]
    if (
        suitable["word_ratio"][0] <= ratio <= suitable["word_ratio"][1]
        and row["authentic_sentence_final"]
        and row["rewrite_sentence_final"]
        and numeric_ok
        and entity_ok
        and not row["rewrite_only_numbers"]
        and row["shared_run"] <= suitable["shared_run_max"]
        and row["negation_abs_diff"] <= suitable["negation_abs_diff_max"]
        and row["paragraph_abs_diff"] <= 2
    ):
        return "SUITABLE_CANDIDATE"
    return "QUESTIONABLE"
