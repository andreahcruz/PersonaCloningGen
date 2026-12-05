"""Check whether entity-only rejections lost a real name or figure."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
LABEL = {"length_hard", "length_band", "numbers_hard", "numbers_soft", "too_similar_hard", "too_similar", "no_shared_words", "rewrite_not_sentence_final", "entities_heuristic", "negation"}
NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,}\b")
INTENSITY_RE = re.compile(r"\b\d+(?:x|X)\b|\b\d+(?:\.\d+)?%")


def causes(row: dict) -> list[str]:
    return [reason for reason in row["reasons"] if reason in LABEL]


def main() -> None:
    audit = {row["pair_id"]: row for row in json.loads((EXP / "metrics/rejection_audit.json").read_text(encoding="utf-8"))["rows"]}
    full = [json.loads(line) for line in (EXP / "CONTRASTIVE_PAIR_CANDIDATES.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    lost_name = 0
    lost_intensity = 0
    clean = 0
    examples = []
    for row in full:
        meta = audit[row["pair_id"]]
        if causes(meta) != ["entities_heuristic"]:
            continue
        names = set(NAME_RE.findall(row["authentic_text"])) - set(NAME_RE.findall(row["rewrite_text"]))
        acronyms = set(ACRONYM_RE.findall(row["authentic_text"])) - set(ACRONYM_RE.findall(row["rewrite_text"]))
        intensity = set(INTENSITY_RE.findall(row["authentic_text"])) - set(INTENSITY_RE.findall(row["rewrite_text"]))
        if names or acronyms:
            lost_name += 1
            if len(examples) < 8:
                examples.append({"pair_id": row["pair_id"], "names": sorted(names)[:6], "acronyms": sorted(acronyms)[:6]})
        elif intensity:
            lost_intensity += 1
        else:
            clean += 1
    print(json.dumps({"entity_only": lost_name + lost_intensity + clean, "lost_name_or_acronym": lost_name, "lost_intensity_only": lost_intensity, "no_name_or_intensity_loss": clean, "examples": examples}, indent=2))


if __name__ == "__main__":
    main()
