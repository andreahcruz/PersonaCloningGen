"""Automated checks on reverse instructions. This is not a human review."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
VISITS = ROOT / "experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_CONTROL_VISITS.jsonl"
MADE = EXP / "raw" / "content_instructions.jsonl"
NUMBER = re.compile(r"\b\d[\d,]*(?:\.\d+)?%?\b")
NAME = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b")
WORD = re.compile(r"[A-Za-z']+")


def words(text: str) -> set[str]:
    return {token.lower() for token in WORD.findall(text or "") if len(token) > 3}


def main() -> None:
    bodies = {json.loads(line)["id"]: json.loads(line) for line in VISITS.read_text(encoding="utf-8").splitlines() if line.strip()}
    rows = [json.loads(line) for line in MADE.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = []
    invented_numbers = 0
    title_only = 0
    body_specific = 0
    copied = 0
    for row in rows:
        source = bodies[row["id"]]
        body = source["output"]
        title = source["title"]
        instruction = row["instruction"]
        body_numbers = set(NUMBER.findall(body))
        title_numbers = set(NUMBER.findall(title))
        inst_numbers = set(NUMBER.findall(instruction))
        invented = sorted(inst_numbers - body_numbers)
        specific_numbers = inst_numbers & body_numbers - title_numbers
        body_names = set(NAME.findall(body))
        title_names = set(NAME.findall(title))
        inst_names = set(NAME.findall(instruction))
        specific_names = inst_names & body_names - title_names
        title_words = words(title)
        inst_words = words(instruction)
        body_words = words(body)
        title_jaccard = len(inst_words & title_words) / max(1, len(inst_words))
        extra = inst_words & body_words - title_words
        grams = {" ".join(body.split()[i:i + 8]) for i in range(max(0, len(body.split()) - 7))}
        inst_grams = [" ".join(instruction.split()[i:i + 8]) for i in range(max(0, len(instruction.split()) - 7))]
        shared = sum(gram in grams for gram in inst_grams)
        is_title = title_jaccard > 0.8 and len(extra) < 5
        is_specific = bool(specific_numbers or specific_names or len(extra) >= 8)
        invented_numbers += bool(invented)
        title_only += is_title
        body_specific += is_specific
        copied += shared > 0
        report.append({
            "id": row["id"],
            "title": title,
            "instruction_words": len(instruction.split()),
            "invented_numbers": invented[:8],
            "specific_numbers": sorted(specific_numbers)[:8],
            "specific_names": sorted(specific_names)[:8],
            "title_word_share": round(title_jaccard, 3),
            "body_words_beyond_title": len(extra),
            "shared_8grams": shared,
            "title_only": is_title,
            "body_specific": is_specific,
        })
    summary = {
        "n": len(rows),
        "invented_number_rows": invented_numbers,
        "title_only_rows": title_only,
        "body_specific_rows": body_specific,
        "rows_with_copied_8gram": copied,
        "gate": {
            "body_specific_at_least": 18,
            "invented_numbers_at_most": 0,
            "title_only_at_most": 3,
            "passed": len(rows) >= 18 and body_specific >= 18 and invented_numbers == 0 and title_only <= 3,
        },
        "rows": report,
    }
    path = EXP / "metrics" / "instruction_sample_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in summary if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
